"""Unit tests for multi-vendor documentation ingestion and prompt configuration."""

from src.config import MULTI_SOURCE_DOC_URLS, TARGET_DOC_URLS
from src.generation.prompts import NO_CONTEXT_RESPONSE, SYSTEM_PROMPT
from src.ingestion.chunker import Chunk
from src.ingestion.embedder import _chunk_to_id
from src.ingestion.scraper import _detect_doc_category, _markdown_mirror_url


def test_detect_doc_category_multi_vendor():
    assert _detect_doc_category("https://docs.stripe.com/webhooks") == "stripe"
    assert _detect_doc_category("https://fastapi.tiangolo.com/async/") == "fastapi"
    assert _detect_doc_category("https://developers.cloudflare.com/workers/get-started/guide/") == "cloudflare"
    assert _detect_doc_category("https://huggingface.co/docs/transformers/quicktour") == "huggingface"
    assert _detect_doc_category("https://nextjs.org/docs/app/getting-started/installation") == "nextjs"
    assert _detect_doc_category("https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview") == "prompt_engineering"


def test_markdown_mirror_url_only_for_claude_docs():
    assert _markdown_mirror_url("https://platform.claude.com/docs/en/intro") == "https://platform.claude.com/docs/en/intro.md"
    assert _markdown_mirror_url("https://docs.stripe.com/webhooks") is None
    assert _markdown_mirror_url("https://fastapi.tiangolo.com/en/latest") is None


def test_chunk_to_id_domain_isolation():
    claude_chunk = Chunk(
        text="hello",
        source_url="https://platform.claude.com/docs/en/intro",
        section_heading="Intro",
        doc_category="general",
        chunk_index=0,
        token_count=1,
    )
    stripe_chunk = Chunk(
        text="hello",
        source_url="https://docs.stripe.com/webhooks",
        section_heading="Webhooks",
        doc_category="stripe",
        chunk_index=0,
        token_count=1,
    )
    fastapi_chunk = Chunk(
        text="hello",
        source_url="https://fastapi.tiangolo.com/webhooks",
        section_heading="Webhooks",
        doc_category="fastapi",
        chunk_index=0,
        token_count=1,
    )

    assert _chunk_to_id(claude_chunk) == "claude-docs-en-intro-chunk-0"
    assert _chunk_to_id(stripe_chunk) == "docs-stripe-com-webhooks-chunk-0"
    assert _chunk_to_id(fastapi_chunk) == "fastapi-tiangolo-com-webhooks-chunk-0"
    assert _chunk_to_id(stripe_chunk) != _chunk_to_id(fastapi_chunk)


def test_target_urls_unique_and_multi_vendor():
    assert len(TARGET_DOC_URLS) == len(set(TARGET_DOC_URLS)), "Duplicate URLs found in TARGET_DOC_URLS"
    joined = "\n".join(MULTI_SOURCE_DOC_URLS)
    for domain in ("docs.stripe.com", "fastapi.tiangolo.com", "developers.cloudflare.com", "huggingface.co", "nextjs.org"):
        assert domain in joined


def test_system_prompt_multi_vendor_and_grounded():
    assert "Colophon" in SYSTEM_PROMPT
    assert NO_CONTEXT_RESPONSE in SYSTEM_PROMPT
    for company in ("Stripe", "FastAPI", "Cloudflare", "Hugging Face", "Next.js", "Anthropic"):
        assert company in SYSTEM_PROMPT
