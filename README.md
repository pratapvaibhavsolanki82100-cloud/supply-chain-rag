# The Docket — Supply Chain RAG

A retrieval-augmented generation app over two supply-chain PDFs (a Performance
Review and a Procurement Policy Handbook), built to answer questions that
require combining a **figure** from one document with a **rule** from the
other — the "cross-document" problem the assignment is built around.

- **Backend:** FastAPI + ChromaDB (persistent) + local sentence-transformer
  embeddings + **Groq** for the LLM (fast, free-tier friendly, OpenAI-compatible-style API)
- **Frontend:** a single static HTML/CSS/JS page — no build step, no npm
  install required
- **Sample data:** two realistic bundled PDFs (`backend/data/`) so you can
  test everything immediately, before dropping in your own assignment PDFs

## Why Groq instead of OpenAI

Groq doesn't currently offer an embeddings endpoint, so this project uses a
**free, local** embedding model (`sentence-transformers/all-MiniLM-L6-v2`,
downloaded once on first run — no API key, no cost) for the retrieval side,
and calls **Groq's `llama-3.3-70b-versatile`** for the generation side. You
only need one API key: `GROQ_API_KEY`.

---

## 1. Get a free Groq API key

1. Go to <https://console.groq.com/keys>
2. Sign up (free) and click **Create API Key**
3. Copy the key — you'll paste it into `backend/.env` below

## 2. Backend setup

```bash
cd backend
python -m venv venv

# activate it
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt

# create your env file
cp .env.example .env            # macOS / Linux
copy .env.example .env          # Windows
```

Open `backend/.env` and paste your key:

```
GROQ_API_KEY=gsk_your_real_key_here
```

Run the API:

```bash
python main.py
```

The backend starts on **http://localhost:8000**. Check it's alive at
<http://localhost:8000/api/health>, and browse the auto-generated API docs at
<http://localhost:8000/docs>.

> First run will download the embedding model (~90 MB) automatically —
> this only happens once.

## 3. Frontend setup

No build step needed. Just open the file:

```
frontend/index.html
```

directly in your browser (double-click it, or right-click → "Open with
Live Server" in VS Code). It talks to the backend at `http://localhost:8000`
by default.

> If your backend runs on a different host/port, open
> `frontend/index.html`, and near the top of the `<script>` block set:
> `window.API_BASE_OVERRIDE = "http://your-host:port";` before the rest of
> the script runs (e.g. add a small inline `<script>window.API_BASE_OVERRIDE=...</script>`
> tag above the main one).

## 4. Try it

1. In the app, click **"Use bundled sample PDFs"** (or drag in your own two
   assignment PDFs and click **Index documents**).
2. Watch the **Ledger** panel update with chunk counts per document type.
3. Ask a cross-document question, e.g.:
   > "Kaveri Metals recorded 1,150 defects per million — which clause does
   > that trigger, and what does it cost the supplier?"
4. Check the **Sources consulted** strip under the answer — it should show
   stamps from *both* the Performance Review and the Policy Handbook.

To use your own assignment PDFs instead of the bundled samples, just drag
them into the intake zone — the app infers document type ("review" vs
"policy") from the filename, so keep "review"/"performance" or
"policy"/"handbook" somewhere in the file names (or edit
`infer_doc_type()` in `backend/rag_engine.py` if you'd rather match on
something else).

---

## Project structure

```
supply-chain-rag/
├── backend/
│   ├── main.py              FastAPI app: /api/index, /api/ask, /api/stats, /api/clear
│   ├── rag_engine.py         extraction, chunking, embeddings, Chroma, Groq prompt
│   ├── requirements.txt
│   ├── .env.example          copy to .env and add your GROQ_API_KEY
│   └── data/
│       ├── Supply_Chain_Performance_Review.pdf   (bundled sample)
│       └── Procurement_Policy_Handbook.pdf       (bundled sample)
├── frontend/
│   └── index.html             the entire frontend, no build step
└── README.md
```

## How the cross-document retrieval works (Stage 6 fix)

`rag_engine.py`'s `retrieve()` does a normal similarity search first. If the
collection contains more than one document type but the results only came
back from one of them, it automatically tops up with a guaranteed minimum
number of chunks from the missing document type(s), using the `doc_type`
metadata field — this is the "retrieve a fixed share from each document"
fix described in the assignment guide (Stage 6), applied automatically on
every question rather than left as a manual toggle.

## Design decisions (for your README, if this is for the assignment)

| Setting | Value | Why |
|---|---|---|
| Chunk size / overlap | 1000 / 150 chars | Keeps numbered penalty clauses attached to their trigger conditions, per Stage 3 |
| Embedding model | `all-MiniLM-L6-v2` (local) | Free, fast, no API key; consistent model used for chunks and questions |
| Vector store | ChromaDB, single collection, persisted to `backend/chroma_store/` | Both documents in one collection so a single query can reach both, per Stage 5 |
| Chunk IDs | `sha256(file + page + chunk_index)`, truncated | Re-indexing **overwrites** instead of duplicating (Stage 5 watch-out) |
| Cross-document fix | Automatic top-up by `doc_type` when one document is missing from results | Stage 6, fix 3 |
| LLM | Groq `llama-3.3-70b-versatile`, temperature 0.2 | Fast + deterministic-ish answers, per Stage 7 |
| Grounding | System prompt forbids outside knowledge, requires explicit refusal, requires figure+clause+action structure | Stage 7 |

## Troubleshooting

- **"backend unreachable" in the top bar** — make sure `python main.py` is
  running in `backend/` and nothing else is using port 8000.
- **CORS errors in the browser console** — the backend already allows all
  origins for local development; if you changed `main.py`'s CORS config,
  revert `allow_origins=["*"]`.
- **Answers say the key isn't set** — check `backend/.env` has a real
  `GROQ_API_KEY` and restart `python main.py` (env vars are only read on
  startup).
- **Restart/persistence test** — stop `python main.py`, start it again,
  and check `/api/stats` still shows your chunk count without re-indexing.
  Data lives in `backend/chroma_store/`.
