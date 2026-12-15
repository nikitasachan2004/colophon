# Colophon

[![CI Pipeline](https://github.com/nikitasachan2004/colophon/actions/workflows/ci.yml/badge.svg)](https://github.com/nikitasachan2004/colophon/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-16-black.svg)](https://nextjs.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Colophon** is a documentation search & Q&A engine that refuses to make things up.

Ask a question across **Stripe, FastAPI, Cloudflare, Hugging Face, Next.js, and Anthropic** docs (**92 pages · 2,821 chunks**). You get an answer strictly grounded in retrieved chunks with inline `[1]` `[2]` source links — or an honest *"I don't have enough information in the documentation to answer that confidently"* when the confidence score is too low.

> Named after the *colophon* at the end of a book — the page that lists the sources and how it was made.

---

## Using the Site

- **`/` (Home):** Overview, live index stats, and clickable cards for all 6 indexed doc sources (click any card to pre-fill `/ask`).
- **`/ask`:** Ask a technical question, inspect latency, read the cited answer, and open the exact doc pages that backed it.
- **`/architecture`:** Full breakdown of the ingestion and query pipeline.
- **`/evaluation`:** Held-out RAGAS benchmark results across all 4 ablation stages.

You can also query the FastAPI backend directly:

```bash
curl -X POST https://colophon-432w.onrender.com/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I verify Stripe webhook signatures?"}'
```

---

## How It Works

```mermaid
flowchart LR
    Q["Question"] --> V["Dense Search\nChromaDB (top-20)"]
    Q --> B["Sparse Search\nBM25 (top-20)"]
    V --> RRF["RRF Fusion\nk=60"]
    B --> RRF
    RRF --> RR["ONNX Cross-Encoder\nReranker (top-5)"]
    RR --> G{"Score >= 0.35?"}
    G -- "No" --> Ref["Explicit Refusal"]
    G -- "Yes" --> LLM["Groq / Ollama\nCited Answer"]
```

**Why this stack:**
- **Structure-aware chunking:** Splits Markdown on `##` / `###` headings with 12% overlap and keeps fenced code blocks intact.
- **Hybrid retrieval (Dense + BM25):** Vectors (`all-MiniLM-L6-v2`) catch meaning; BM25 catches exact symbols like `Stripe-Signature` or `Depends()`. Reciprocal Rank Fusion merges both.
- **INT8 ONNX on 512MB RAM:** Both the embedder and `ms-marco-MiniLM-L-6-v2` reranker run as quantized ONNX models so the Docker container fits inside Render's free 512MB tier.
- **Measured with RAGAS (25 held-out questions):** `Recall@5 = 0.90` · `Faithfulness = 0.706` · `Context Precision = 0.861` · `OOD Refusal = 1.00`.

---

## Build & Run It Yourself

### 1. Local Development

```bash
git clone https://github.com/nikitasachan2004/colophon.git
cd colophon

# Backend (FastAPI)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # Add GROQ_API_KEY (or set LLM_BACKEND=ollama)
uvicorn src.api.main:app --reload --port 8000

# Frontend (Next.js)
cd frontend-web
npm install
cp .env.local.example .env.local   # NEXT_PUBLIC_API_URL=http://localhost:8000
npm run dev                        # http://localhost:3000
```

### 2. Run with Docker

```bash
cp .env.example .env   # Add GROQ_API_KEY
docker compose -f docker/docker-compose.yml up --build
```

### 3. Index Your Own Docs

Add your URLs to `TARGET_DOC_URLS` in `src/config.py`, then re-run ingestion:

```bash
.venv/bin/python -c "from src.ingestion.embedder import run_ingestion; from src.retrieval.bm25_search import build_bm25_index; run_ingestion(); build_bm25_index()"
```

### 4. Run Tests & Checks

```bash
.venv/bin/pytest -v
cd frontend-web && npm run lint && npm run build
```

---

## Repo Structure

```
├── src/
│   ├── api/            # FastAPI app, /query & /health routes, rate limiting & security headers
│   ├── ingestion/      # Markdown/HTML scraper, structure-aware chunker, ONNX embedder
│   ├── retrieval/      # ChromaDB vector search, BM25, RRF fusion, ONNX reranker
│   ├── generation/     # Groq & Ollama backends + grounded citation prompts
│   └── evaluation/     # RAGAS ablation & latency benchmark scripts
├── frontend-web/       # Next.js 16 App Router UI (/, /ask, /architecture, /evaluation)
├── tests/              # Unit & integration tests (29 passing)
├── docker/             # Dockerfile.api & docker-compose.yml
└── data/chroma_db/     # Pre-built ChromaDB vector store (2,821 chunks)
```
