# Colophon

[![CI Pipeline](https://github.com/nikitasachan2004/colophon/actions/workflows/ci.yml/badge.svg)](https://github.com/nikitasachan2004/colophon/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-16-black.svg)](https://nextjs.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Colophon** is a citation-grounded developer documentation search & Q&A engine built to stop LLMs from inventing API flags.

It indexes **92 documentation pages (2,821 chunks)** across **6 engineering sources** — **Stripe, FastAPI, Cloudflare, Hugging Face, Next.js, and Anthropic** — and answers questions strictly from retrieved chunks with inline `[1]` `[2]` citations. If the cross-encoder confidence score is too low, it refuses instead of guessing.

> **Held-out RAGAS benchmark (25 questions, 4-stage ablation):**
> `Recall@5 = 0.90` · `Faithfulness = 0.706` · `Context Precision = 0.861` · `OOD Refusal = 1.00`

---

## Why I Built It

- **Multi-Source Index:** Covers real-world docs developers actually hit daily (webhooks, auth, async dependencies, Workers `fetch`, App Router, Transformers pipelines, prompt caching).
- **Structure-Aware Chunking:** Splits Markdown along `##`/`###` headings with 12% overlap and never slices a fenced code block in half.
- **Hybrid Search (Dense + BM25 + RRF):** Dense vectors (`all-MiniLM-L6-v2`) catch semantic meaning; `rank_bm25` catches exact symbols like `Stripe-Signature` or `Depends()`. Reciprocal Rank Fusion (`k=60`) merges both.
- **INT8 ONNX Reranker (512MB RAM Friendly):** Quantized ONNX cross-encoder (`ms-marco-MiniLM-L-6-v2`) scores query-chunk pairs so the whole backend fits comfortably inside Render's free 512MB container.
- **Honest Refusal Gate:** Below threshold? Returns `"I don't have enough information in the documentation to answer that confidently."`

---

## Architecture

```mermaid
flowchart TD
    subgraph INGEST["Ingestion Pipeline (offline / batch)"]
        A["Multi-Vendor Docs\n92 pages · 6 sources"] --> B["Scraper\nMarkdown + BS4"]
        B --> C["Structure-Aware Chunker\nheading splits · atomic code"]
        C --> D["ONNX Embedder\nall-MiniLM-L6-v2"]
        D --> E[("ChromaDB\n2,821 chunks")]
        C --> F[("BM25 Index\nrank_bm25")]
    end

    subgraph QUERY["Query Pipeline (online)"]
        G["User Question"] --> H["Dense Search (top-20)"]
        G --> I["BM25 Search (top-20)"]
        E --> H
        F --> I
        H --> J["RRF Fusion (k=60)"]
        I --> J
        J --> K["ONNX Cross-Encoder Reranker"]
        K --> L{"Score >= threshold?"}
        L -- No --> M["Explicit Refusal"]
        L -- Yes --> N["Grounded Prompt + Citations"]
        N --> O["Groq (prod) / Ollama (dev)"]
    end
```

---

## Quick Start (Local)

```bash
# 1. Python backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set GROQ_API_KEY (or LLM_BACKEND=ollama)
uvicorn src.api.main:app --reload --port 8000

# 2. Next.js frontend
cd frontend-web
npm install
npm run dev            # http://localhost:3000
```

### Run Tests

```bash
.venv/bin/pytest -v
cd frontend-web && npm run lint && npm run build
```

---

## Project Layout

```
├── src/
│   ├── api/            # FastAPI app, /query & /health routes, Pydantic schemas
│   ├── ingestion/      # Scraper (Markdown/HTML), structure-aware chunker, ONNX embedder
│   ├── retrieval/      # ChromaDB vector search, BM25, RRF fusion, ONNX reranker
│   ├── generation/     # Groq & Ollama backends + grounded citation prompts
│   └── evaluation/     # RAGAS ablation & latency benchmark scripts
├── frontend-web/       # Next.js 16 App Router UI (/, /ask, /architecture, /evaluation)
├── tests/              # Unit & integration tests
├── docker/             # Dockerfile.api & docker-compose.yml
└── data/chroma_db/     # Pre-built ChromaDB vector store
```
