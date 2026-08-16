"""
rag_engine.py
--------------
Core RAG logic for the Supply Chain RAG system.

Pipeline:
  PDF -> per-page text extraction -> recursive character chunking (with overlap)
      -> local sentence-transformer embeddings -> persistent ChromaDB collection
      -> cross-document-aware retrieval -> grounded prompt -> Groq LLM answer

Design notes (mirroring the assignment's "clerk" model):
  - Every chunk carries metadata: source file name, page number, and a
    simple `doc_type` (review / policy / other) inferred from the filename.
  - Chunk IDs are STABLE (hash of file + page + chunk index) so re-running
    ingestion overwrites existing chunks instead of duplicating them.
  - Retrieval uses a hybrid strategy: a normal similarity search, topped up
    with a guaranteed minimum number of chunks from each distinct document
    type seen in the collection. This directly addresses the "clerk brings
    pages from only one cabinet" failure mode described in the guide.
"""

import os
import re
import hashlib
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_store")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "supply_chain_rag")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
DEFAULT_TOP_K = int(os.getenv("TOP_K", "6"))

SYSTEM_PROMPT = """You are a procurement assistant for a manufacturing company. You answer \
questions ONLY using the context chunks provided below, which come from two internal \
documents: a Supply Chain Performance Review and a Procurement Policy Handbook.

Rules you must follow exactly:
1. Answer only from the provided context. Do not use outside knowledge of how procurement \
"usually" works, and do not invent numbers, clauses, or policies that are not in the context.
2. If the context does not contain enough information to answer, say so plainly — for example: \
"The provided documents do not contain enough information to answer this." Do not guess.
3. When an answer requires combining a figure from one document with a rule from the other, \
state all three parts explicitly and separately: (a) the figure, (b) the exact clause/rule it \
triggers, and (c) the resulting action or consequence. Do not merge these into a vague summary.
4. Always mention which document(s) (Performance Review and/or Policy Handbook) and page number(s) \
your answer is drawn from, in addition to the structured source list the app already shows.
5. Be precise and concise. Prefer exact figures and clause names over paraphrase when they matter.
"""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    id: str
    text: str
    file_name: str
    page: int
    doc_type: str
    chunk_index: int


@dataclass
class IndexStats:
    files_processed: int = 0
    total_chunks: int = 0
    per_file_chunks: Dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def extract_pages(pdf_path: str) -> List[Dict[str, Any]]:
    """Return a list of {page, text} dicts for a PDF, 1-indexed pages."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = re.sub(r"[ \t]+", " ", text).strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages


def infer_doc_type(file_name: str) -> str:
    lower = file_name.lower()
    if "review" in lower or "performance" in lower:
        return "review"
    if "policy" in lower or "handbook" in lower:
        return "policy"
    return "other"


# ---------------------------------------------------------------------------
# Chunking — recursive character splitting with overlap
# ---------------------------------------------------------------------------

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_text(text: str, chunk_size: int, separators: List[str]) -> List[str]:
    """Recursively split text on the first separator that produces pieces
    small enough to fit chunk_size, falling back to smaller separators."""
    if len(text) <= chunk_size:
        return [text]

    sep = separators[0] if separators else ""
    remaining_seps = separators[1:]

    if sep == "":
        # Last resort: hard character split
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    chunks: List[str] = []
    current = ""
    for part in parts:
        candidate = (current + sep + part) if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(part) > chunk_size:
                chunks.extend(_split_text(part, chunk_size, remaining_seps))
                current = ""
            else:
                current = part
    if current:
        chunks.append(current)
    return chunks


def recursive_chunk(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Recursive-character chunking with overlap applied between adjacent chunks."""
    raw_chunks = _split_text(text, chunk_size, _SEPARATORS)
    raw_chunks = [c.strip() for c in raw_chunks if c.strip()]

    if overlap <= 0 or len(raw_chunks) <= 1:
        return raw_chunks

    overlapped = []
    for i, chunk in enumerate(raw_chunks):
        if i == 0:
            overlapped.append(chunk)
        else:
            prev_tail = raw_chunks[i - 1][-overlap:]
            overlapped.append((prev_tail + " " + chunk).strip())
    return overlapped


def make_chunk_id(file_name: str, page: int, chunk_index: int) -> str:
    raw = f"{file_name}::{page}::{chunk_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def build_chunks_for_file(pdf_path: str, file_name: str) -> List[Chunk]:
    doc_type = infer_doc_type(file_name)
    pages = extract_pages(pdf_path)
    chunks: List[Chunk] = []
    global_idx = 0
    for p in pages:
        pieces = recursive_chunk(p["text"], CHUNK_SIZE, CHUNK_OVERLAP)
        for piece in pieces:
            chunks.append(Chunk(
                id=make_chunk_id(file_name, p["page"], global_idx),
                text=piece,
                file_name=file_name,
                page=p["page"],
                doc_type=doc_type,
                chunk_index=global_idx,
            ))
            global_idx += 1
    return chunks


# ---------------------------------------------------------------------------
# RAG Engine — wraps Chroma + embeddings + Groq
# ---------------------------------------------------------------------------

class RagEngine:
    def __init__(self):
        os.makedirs(CHROMA_DIR, exist_ok=True)
        self.client = chromadb.PersistentClient(path=CHROMA_DIR)

        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        self.groq_client: Optional[Groq] = None
        if GROQ_API_KEY:
            self.groq_client = Groq(api_key=GROQ_API_KEY)

    # -- indexing ------------------------------------------------------

    def index_files(self, file_paths: List[str]) -> IndexStats:
        stats = IndexStats()
        for path in file_paths:
            file_name = os.path.basename(path)
            chunks = build_chunks_for_file(path, file_name)
            if not chunks:
                continue

            ids = [c.id for c in chunks]
            docs = [c.text for c in chunks]
            metadatas = [
                {
                    "file_name": c.file_name,
                    "page": c.page,
                    "doc_type": c.doc_type,
                    "chunk_index": c.chunk_index,
                }
                for c in chunks
            ]

            # Stable IDs -> upsert overwrites instead of duplicating on re-run
            self.collection.upsert(ids=ids, documents=docs, metadatas=metadatas)

            stats.files_processed += 1
            stats.total_chunks += len(chunks)
            stats.per_file_chunks[file_name] = len(chunks)

        return stats

    def clear(self):
        try:
            self.client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def get_stats(self) -> Dict[str, Any]:
        count = self.collection.count()
        doc_types: Dict[str, int] = {}
        files: Dict[str, int] = {}
        if count > 0:
            data = self.collection.get(include=["metadatas"])
            for m in data["metadatas"]:
                dt = m.get("doc_type", "other")
                fn = m.get("file_name", "unknown")
                doc_types[dt] = doc_types.get(dt, 0) + 1
                files[fn] = files.get(fn, 0) + 1
        return {
            "collection_name": COLLECTION_NAME,
            "persist_directory": os.path.abspath(CHROMA_DIR),
            "total_chunks": count,
            "chunks_by_doc_type": doc_types,
            "chunks_by_file": files,
            "embedding_model": EMBEDDING_MODEL,
            "llm_model": GROQ_MODEL,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
        }

    # -- retrieval -------------------------------------------------------

    def _known_doc_types(self) -> List[str]:
        count = self.collection.count()
        if count == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        return sorted({m.get("doc_type", "other") for m in data["metadatas"]})

    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K) -> List[Dict[str, Any]]:
        """Hybrid cross-document retrieval.

        Step 1: plain similarity search for top_k chunks.
        Step 2: if the collection has more than one document type but the
                plain search only returned chunks from one type, top up with
                a guaranteed minimum of chunks from each missing type
                (Stage 6, fix 3 — 'retrieve a fixed share from each document').
        Results are de-duplicated by chunk id and returned sorted by distance.
        """
        if self.collection.count() == 0:
            return []

        result = self.collection.query(
            query_texts=[question],
            n_results=min(top_k, self.collection.count()),
        )
        merged: Dict[str, Dict[str, Any]] = {}
        self._merge_query_result(merged, result)

        doc_types_present = self._known_doc_types()
        types_returned = {v["metadata"]["doc_type"] for v in merged.values()}
        missing_types = [t for t in doc_types_present if t not in types_returned]

        if missing_types:
            per_type_k = max(2, top_k // 2)
            for dtype in missing_types:
                topped_up = self.collection.query(
                    query_texts=[question],
                    n_results=per_type_k,
                    where={"doc_type": dtype},
                )
                self._merge_query_result(merged, topped_up)

        ranked = sorted(merged.values(), key=lambda x: x["distance"])
        return ranked

    @staticmethod
    def _merge_query_result(merged: Dict[str, Dict[str, Any]], result: Dict[str, Any]):
        if not result.get("ids") or not result["ids"][0]:
            return
        ids = result["ids"][0]
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]
        for i, cid in enumerate(ids):
            if cid not in merged or dists[i] < merged[cid]["distance"]:
                merged[cid] = {
                    "id": cid,
                    "text": docs[i],
                    "metadata": metas[i],
                    "distance": dists[i],
                }

    # -- generation ------------------------------------------------------

    def ask(self, question: str, top_k: int = DEFAULT_TOP_K) -> Dict[str, Any]:
        if self.collection.count() == 0:
            return {
                "answer": "No documents have been indexed yet. Please upload and index your PDFs first.",
                "sources": [],
                "retrieved_doc_types": [],
            }

        retrieved = self.retrieve(question, top_k=top_k)

        if not retrieved:
            return {
                "answer": "The provided documents do not contain enough information to answer this.",
                "sources": [],
                "retrieved_doc_types": [],
            }

        context_blocks = []
        sources = []
        for r in retrieved:
            meta = r["metadata"]
            label = f"[{meta['file_name']} — page {meta['page']}]"
            context_blocks.append(f"{label}\n{r['text']}")
            sources.append({
                "file_name": meta["file_name"],
                "page": meta["page"],
                "doc_type": meta["doc_type"],
                "snippet": r["text"][:220] + ("…" if len(r["text"]) > 220 else ""),
            })

        context_text = "\n\n---\n\n".join(context_blocks)
        doc_types_hit = sorted({s["doc_type"] for s in sources})

        user_prompt = f"""CONTEXT CHUNKS:
{context_text}

QUESTION:
{question}

Answer the question using only the context chunks above, following all rules in your instructions."""

        if not self.groq_client:
            return {
                "answer": (
                    "GROQ_API_KEY is not set on the server. Add it to backend/.env and restart "
                    "the backend to get generated answers. (Retrieval is working — see sources below.)"
                ),
                "sources": sources,
                "retrieved_doc_types": doc_types_hit,
            }

        completion = self.groq_client.chat.completions.create(
            model=GROQ_MODEL,
            temperature=0.2,
            max_tokens=800,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        answer = completion.choices[0].message.content

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_doc_types": doc_types_hit,
        }


# Singleton engine instance used by the FastAPI app
_engine: Optional[RagEngine] = None


def get_engine() -> RagEngine:
    global _engine
    if _engine is None:
        _engine = RagEngine()
    return _engine
