"""
FastAPI application — the backend API for the RAG Knowledge Assistant.

Why FastAPI: async support for I/O-bound LLM/embedding calls, automatic interactive
API docs at /docs, and the dominant choice across 2026 AI-engineer project references
(architecture.md §2.7).
"""

from __future__ import annotations

import os

# Limit thread allocations & force CPU for free tier hosting
os.environ["FORCE_CPU_RERANKER"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import asyncio
import hmac
import logging
import sys
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import health, query
from src.config import ENABLE_ADMIN, RERANKER_MODEL

logger = logging.getLogger(__name__)

# Startup must complete within this many seconds. A hang almost always means a
# hidden network call (e.g. HF hub download, tiktoken fetch). Exits non-zero so
# Render reports a fast, visible failure instead of a silent 5-minute timeout.
_STARTUP_TIMEOUT_SECONDS = 45


async def _load_models() -> None:
    """Pre-load all models and indexes. Runs inside the startup watchdog."""
    # Limit PyTorch threads & disable gradient tracking if torch was already imported
    if "torch" in sys.modules:
        try:
            import torch

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            torch.set_grad_enabled(False)
        except Exception:
            pass

    # Pre-load embedding model
    try:
        from src.ingestion.embedder import get_collection, get_embedding_model

        model = get_embedding_model()
        model.encode(["warmup"])
        collection = get_collection()
        logger.info("ChromaDB loaded: %d chunks indexed", collection.count())
    except Exception as exc:
        logger.warning("Could not pre-load embeddings/ChromaDB: %s", exc)

    # Pre-load BM25 index
    try:
        from src.retrieval.bm25_search import _ensure_index_loaded

        _ensure_index_loaded()
    except Exception as exc:
        logger.warning("Could not pre-load BM25 index: %s", exc)

    # Pre-load cross-encoder reranker model
    try:
        from src.retrieval.reranker import _get_reranker

        reranker = _get_reranker()
        if hasattr(reranker, "predict"):
            reranker.predict([["warmup", "warmup"]])
        logger.info("Reranker model (%s) pre-loaded successfully", RERANKER_MODEL)
    except Exception as exc:
        logger.warning("Could not pre-load reranker: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: pre-load models and indexes so the first query isn't slow.
    Shutdown: clean up resources.

    The watchdog (asyncio.wait_for) kills the process if startup exceeds
    _STARTUP_TIMEOUT_SECONDS. That almost always means a hidden network call —
    fix it rather than raising the timeout.
    """
    logger.info("Starting RAG Knowledge Assistant API...")
    try:
        await asyncio.wait_for(_load_models(), timeout=_STARTUP_TIMEOUT_SECONDS)
        logger.info(
            "Startup complete — all models loaded within %ds", _STARTUP_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        logger.critical(
            "STARTUP TIMED OUT after %ds — likely a hidden network call or model download. "
            "Check HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE, and tiktoken cache.",
            _STARTUP_TIMEOUT_SECONDS,
        )
        sys.exit(1)

    yield

    logger.info("Shutting down RAG Knowledge Assistant API")


_IS_PROD = os.getenv("ENVIRONMENT", "").lower() == "production" or os.getenv("RENDER", "").lower() == "true"

app = FastAPI(
    title="Colophon — Multi-Source Developer Docs Assistant",
    description="Retrieval-Augmented Generation system across official developer docs (Stripe, FastAPI, Cloudflare, Hugging Face, Next.js, Anthropic). Grounds every answer in cited source chunks.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None if _IS_PROD else "/docs",
    redoc_url=None if _IS_PROD else "/redoc",
    openapi_url=None if _IS_PROD else "/openapi.json",
)

# Sliding-window in-memory rate limiter (per client IP)
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
_QUERY_RATE_LIMIT = int(os.getenv("QUERY_RATE_LIMIT", "30"))
_ADMIN_RATE_LIMIT = 5


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next) -> Response:
    path = request.url.path
    if path in ("/query", "/admin/reingest"):
        ip = _client_ip(request)
        limit = _ADMIN_RATE_LIMIT if path.startswith("/admin") else _QUERY_RATE_LIMIT
        bucket_key = f"{ip}:{path}"
        now = time.monotonic()
        bucket = _RATE_BUCKETS[bucket_key]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= limit:
            logger.warning("Rate limit exceeded for %s on %s", ip, path)
            return JSONResponse(status_code=429, content={"detail": "Too many requests. Please slow down."})
        bucket.append(now)

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if _IS_PROD:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    if path.startswith("/admin"):
        response.headers["Cache-Control"] = "no-store"
    return response


# CORS — explicit allowlist (no wildcard credentials).
_EXTRA = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]

ALLOWED_ORIGINS = [
    *([] if _IS_PROD else ["http://localhost:3000", "http://localhost:8501"]),
    *_EXTRA,
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"https://colophon(-[a-z0-9-]+)?\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

# Register routes
app.include_router(query.router, tags=["Query"])
app.include_router(health.router, tags=["Health"])


# Admin endpoint — dev-only & requires X-Admin-Key when enabled
if ENABLE_ADMIN:
    from fastapi import APIRouter

    admin_router = APIRouter(prefix="/admin", tags=["Admin"])

    @admin_router.post("/reingest")
    async def reingest(request: Request):
        """Trigger the ingestion pipeline manually. Requires X-Admin-Key."""
        expected_key = os.getenv("ADMIN_API_KEY", "")
        provided_key = request.headers.get("X-Admin-Key", "")
        if not expected_key or not hmac.compare_digest(provided_key, expected_key):
            logger.warning("Unauthorized /admin/reingest attempt from %s", _client_ip(request))
            raise HTTPException(status_code=403, detail="Forbidden")

        from src.ingestion.embedder import run_ingestion

        count = run_ingestion()
        return {"status": "ok", "chunks_ingested": count}

    app.include_router(admin_router)


if __name__ == "__main__":
    import uvicorn
    from src.config import API_HOST, API_PORT

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=API_HOST, port=API_PORT)
