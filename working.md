# RAG LLM — Project Working Guide

## Overview

This is a **Retrieval-Augmented Generation (RAG)** application that lets you:

1. **Ingest** PDF documents → chunk → embed → store in a local Qdrant vector database.
2. **Query** natural-language questions → embed question → retrieve relevant chunks → answer via an LLM.

The stack:
| Layer | Technology |
|---|---|
| Backend API | FastAPI + Uvicorn |
| Background jobs | Inngest (local dev server) |
| Embeddings + LLM | OpenRouter API (`text-embedding-3-large`, `gpt-4o-mini`) |
| PDF loading + chunking | LlamaIndex (`PDFReader`, `SentenceSplitter`) |
| Vector store | Qdrant (local on-disk mode — no Docker needed) |
| Frontend UI | Streamlit |

---

## Project Structure

```
ragllm/
├── main.py               # FastAPI app — API endpoints + Inngest functions
├── ui.py                 # Streamlit frontend
├── data_loader.py        # PDF loading, chunking, embedding
├── customs.py            # Shared Pydantic models
├── qdrant_storage/
│   └── vector_db.py      # QdrantStorage class (local on-disk mode)
├── pyproject.toml        # Project dependencies (managed by uv)
├── .env                  # Environment variables
└── .python-version       # Python 3.12
```

---

## How to Run

### Prerequisites

- Python **3.12** installed
- [`uv`](https://docs.astral.sh/uv/) package manager installed
- [`Inngest Dev Server`](https://www.inngest.com/docs/local-development) installed
- An **OpenRouter API key** in `.env`

### Step 1 — Install dependencies

```powershell
cd c:\ragllm
uv sync
```

> `uv sync` reads `pyproject.toml` and installs all dependencies into the `.venv`.

### Step 2 — Start the FastAPI backend

Open a terminal and run:

```powershell
cd c:\ragllm
.\.venv\Scripts\uvicorn main:app --reload --port 8000
```

The API will be available at **http://localhost:8000**  
Interactive docs: **http://localhost:8000/docs**

### Step 3 — Start the Inngest Dev Server

Open a **second terminal** and run:

```powershell
npx inngest-cli@latest dev -u http://localhost:8000/api/inngest
```

> Inngest acts as a durable background job runner. The FastAPI app registers its functions with the Inngest server. Inngest calls them back when events are triggered.

### Step 4 — Start the Streamlit Frontend

Open a **third terminal** and run:

```powershell
cd c:\ragllm
.\.venv\Scripts\streamlit run ui.py
```

The UI opens at **http://localhost:8501**

---

## Architecture & Data Flow

```
User uploads PDF (Streamlit UI)
        │
        ▼
POST /ingest  (FastAPI)
        │
        ▼
inngest_client.send(Event("rag/ingest_pdf", {pdf_path, source_id}))
        │
        ▼
Inngest Dev Server picks up the event and calls back FastAPI
        │
        ▼  [Step 1: load-and-chunk]
data_loader.load_and_chunk_pdf(pdf_path)
  └─ LlamaIndex PDFReader → list of page texts
  └─ SentenceSplitter(chunk_size=1000, overlap=200) → list of string chunks
        │
        ▼  [Step 2: embed-and-upsert]
data_loader.embed_text(chunks)
  └─ OpenRouter API → text-embedding-3-large → list of 3072-dim vectors
        │
        ▼
QdrantStorage.upsert(ids, vectors, payloads)
  └─ Stored on disk in qdrant_storage/ folder


User types a question (Streamlit UI)
        │
        ▼
POST /query  (FastAPI)
        │
        ▼
embed_text([question])  →  3072-dim query vector
        │
        ▼
QdrantStorage.search(query_vector, top_k=5)
  └─ Cosine similarity search → top-k chunks + source filenames
        │
        ▼
OpenRouter LLM call (gpt-4o-mini)
  └─ System: "Answer strictly using the provided context."
  └─ User: Context block + question
        │
        ▼
Response: { answer, sources, num_contexts }
        │
        ▼
Displayed in Streamlit UI
```

---

## File-by-File Logic

### `main.py` — FastAPI Backend

| Endpoint / Function | Purpose |
|---|---|
| `POST /ingest` | Accepts `{pdf_path, source_id}`, fires Inngest event `rag/ingest_pdf` |
| `rag_ingest_pdf` | Inngest function — two durable steps: load+chunk, then embed+upsert |
| `POST /query` | Embeds question, searches Qdrant, calls LLM, returns answer + sources |

**Key detail:** Inngest steps are **durable** — if the process crashes mid-way through a PDF ingestion, Inngest will retry only the failed step, not the whole function.

### `data_loader.py` — PDF Pipeline

- Uses `llama_index.readers.file.PDFReader` to extract text from each PDF page.
- `SentenceSplitter` splits text into overlapping 1000-token chunks (200 token overlap) to preserve context across chunk boundaries.
- `embed_text()` calls **OpenRouter's** `text-embedding-3-large` (3072 dimensions) to convert text to vectors.

### `qdrant_storage/vector_db.py` — Vector Database

- Uses **Qdrant in local on-disk mode** — data is persisted to the `qdrant_storage/` directory automatically.
- No Docker container or Qdrant server process needed.
- If a collection exists but has the wrong vector dimension, it is automatically recreated.
- `upsert()` stores vectors with `{source, text}` payloads.
- `search()` returns the top-k text contexts and deduplicated source file names.

### `customs.py` — Pydantic Models

| Model | Fields |
|---|---|
| `RAGChunkSrc` | `chunks: list[str]`, `source_id: str` |
| `RAGUpsertResult` | `ingested: int` |
| `RAGSearchResult` | `contexts: list[str]`, `sources: list[str]` |
| `RAGQueryResult` | `answer: str`, `sources: list[str]`, `num_contexts: int` |

### `ui.py` — Streamlit Frontend

- **Upload section**: Saves uploaded PDF to a temp file, sends actual path to `/ingest`.
- **Query section**: Takes user's question, POSTs to `/query`, displays the LLM answer and source file names.

---

## Environment Variables

`.env` file:

```env
OPENROUTER_API_KEY=sk-or-v1-...
```

All API calls (both embeddings and LLM completions) go through **OpenRouter** (`https://openrouter.ai/api/v1`), which is API-compatible with OpenAI's SDK.

---

## Bugs Fixed

| # | File | Bug | Fix Applied |
|---|---|---|---|
| 1 | `ui.py` | `POST /test/ingest` was called — always ingested hardcoded `"sample.pdf"`, ignoring the uploaded file | Changed to `POST /ingest` with `{pdf_path, source_id}` from the actual temp file |
| 2 | `main.py` | `/test/ingest` hardcoded `"sample.pdf"` | Replaced with `/ingest` endpoint that accepts `IngestRequest` body |
| 3 | `main.py` | `inngest_client.send("rag/ingest_pdf", {...})` — wrong signature (two positional args) → TypeError at runtime | Fixed to use `inngest.Event(name=..., data=...)` |
| 4 | `vector_db.py` | Connected to `http://localhost:6333` requiring a running Qdrant HTTP server / Docker | Switched to `QdrantClient(path=...)` for local on-disk persistence — no server needed |
| 5 | `pyproject.toml` | Missing `openai` dep (used in `main.py`, `data_loader.py`); Missing `pypdf` (required by LlamaIndex PDFReader) | Added both deps |
| 6 | `pyproject.toml` | Unused `google-generativeai` and `llama-index-embeddings-gemini` deps (leftover from Gemini prototype) | Removed both |
| 7 | `ui.py` | `Ask` button would send empty string if question was blank | Added `if not question.strip()` guard with warning |

---

## API Reference

### `POST /ingest`
```json
Request:  { "pdf_path": "/tmp/file.pdf", "source_id": "myfile.pdf" }
Response: { "status": "event sent", "pdf_path": "/tmp/file.pdf" }
```

### `POST /query`
```json
Request:  { "question": "What is the main topic?", "top_k": 5 }
Response: { "answer": "...", "sources": ["myfile.pdf"], "num_contexts": 3 }
```

### `GET /docs`
Interactive Swagger UI for all endpoints (FastAPI auto-generated).
