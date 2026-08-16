"""
main.py
-------
FastAPI backend for the Supply Chain RAG system.

Endpoints:
  GET  /api/health              -> liveness check
  GET  /api/stats                -> collection statistics (Stage 10 requirement)
  POST /api/index                -> upload PDFs and index them
  POST /api/index-sample         -> index the two bundled sample PDFs in data/
  POST /api/ask                  -> ask a question, get answer + sources
  POST /api/clear                -> wipe the collection (for testing the restart / re-index flow)
"""

import os
import shutil
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_engine import get_engine, DEFAULT_TOP_K

app = FastAPI(title="Supply Chain RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local dev / assignment use — tighten for real deployment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "data", "uploads")
SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(UPLOAD_DIR, exist_ok=True)


class AskRequest(BaseModel):
    question: str
    top_k: int = DEFAULT_TOP_K


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/stats")
def stats():
    engine = get_engine()
    return engine.get_stats()


@app.post("/api/index")
async def index_documents(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    saved_paths = []
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Only PDF files are supported: {f.filename}")
        dest = os.path.join(UPLOAD_DIR, f.filename)
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved_paths.append(dest)

    engine = get_engine()
    result = engine.index_files(saved_paths)
    return {
        "files_processed": result.files_processed,
        "total_chunks": result.total_chunks,
        "per_file_chunks": result.per_file_chunks,
    }


@app.post("/api/index-sample")
def index_sample():
    """Index the two bundled example PDFs shipped in backend/data/."""
    candidates = [
        os.path.join(SAMPLE_DIR, "Supply_Chain_Performance_Review.pdf"),
        os.path.join(SAMPLE_DIR, "Procurement_Policy_Handbook.pdf"),
    ]
    existing = [p for p in candidates if os.path.exists(p)]
    if not existing:
        raise HTTPException(status_code=404, detail="Sample PDFs not found in backend/data/.")

    engine = get_engine()
    result = engine.index_files(existing)
    return {
        "files_processed": result.files_processed,
        "total_chunks": result.total_chunks,
        "per_file_chunks": result.per_file_chunks,
    }


@app.post("/api/ask")
def ask(req: AskRequest):
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    engine = get_engine()
    return engine.ask(req.question.strip(), top_k=req.top_k)


@app.post("/api/clear")
def clear():
    engine = get_engine()
    engine.clear()
    return {"status": "cleared"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
