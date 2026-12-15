"""Security regression tests for API headers, input validation, CORS, and error masking."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.main import app


def test_security_headers_present():
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"
    assert resp.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert "geolocation=()" in resp.headers.get("permissions-policy", "")


def test_query_input_validation():
    with TestClient(app) as client:
        assert client.post("/query", json={"question": "a"}).status_code == 422
        assert client.post("/query", json={"question": "x" * 1001}).status_code == 422
        assert client.post("/query", json={"question": "Valid question?", "top_k": 50}).status_code == 422


def test_internal_llm_error_not_leaked():
    from src.retrieval.vector_search import SearchResult

    fake_chunk = SearchResult(
        chunk_id="c1",
        text="Stripe webhooks use HMAC-SHA256.",
        score=0.9,
        source_url="https://docs.stripe.com/webhooks",
        section_heading="Webhooks",
        doc_category="stripe",
    )
    with (
        patch("src.api.routes.query.vector_search", return_value=[fake_chunk]),
        patch("src.api.routes.query.bm25_search", return_value=[fake_chunk]),
        patch("src.api.routes.query.reciprocal_rank_fusion", return_value=[fake_chunk]),
        patch("src.api.routes.query.rerank", return_value=([fake_chunk], True)),
        patch("src.api.routes.query.llm_client.generate", side_effect=RuntimeError("SECRET_INTERNAL_TRACE")),
    ):
        with TestClient(app) as client:
            resp = client.post("/query", json={"question": "How do Stripe webhooks work?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "SECRET_INTERNAL_TRACE" not in body["answer"]
    assert "Unable to generate an answer right now" in body["answer"]


def test_cors_blocks_untrusted_origin():
    with TestClient(app) as client:
        resp = client.options(
            "/query",
            headers={
                "Origin": "https://evil-attacker.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
    assert resp.headers.get("access-control-allow-origin") is None
