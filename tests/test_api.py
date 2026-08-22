"""Integration test: FastAPI app end-to-end (ingest sample doc, query, cite)."""

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ingestion.run import ingest  # noqa: E402
from api.main import app  # noqa: E402

SAMPLE = "eval/eval_dataset/sample/acme_report.html"


@pytest.fixture(scope="module")
def client():
    from api.main import get_pipeline

    pipeline = get_pipeline()  # must match the store the app uses
    ingest(SAMPLE, chunker_name="recursive", store=pipeline["store"])
    with TestClient(app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["store_count"] > 0


def test_query_returns_grounded_answer(client):
    resp = client.post(
        "/query",
        json={"question": "What was Acme Corp revenue in 2024?", "top_k": 5},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "41.2" in data["answer"]
    assert data["route"] in {"vector", "vector+sql"}  # 'revenue' hints structured
    assert data["sources"], "answer must carry sources"
    assert any("acme_report.html" in s["source_path"] for s in data["sources"])
    assert data["hits"]


def test_query_allows_cors_preflight(client):
    resp = client.options(
        "/query",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_ingest_accepts_uploaded_markdown(client):
    resp = client.post(
        "/ingest",
        data={"use_contextual": "false"},
        files={"files": ("notes.md", b"# Notes\n\nRevenue was 42.\n", "text/markdown")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["documents"] == 1
    assert data["chunks"] > 0


def test_query_with_rerank_and_hyde(client):
    resp = client.post(
        "/query",
        json={
            "question": "What is the ACME-4711 license price?",
            "rerank": True,
            "hyde": True,
            "top_k": 5,
        },
    )
    assert resp.status_code == 200
    assert "49" in resp.json()["answer"]


def test_structured_question_routes_to_sql(client):
    resp = client.post(
        "/query",
        json={"question": "How many employees does Acme Corp have in total?"},
    )
    assert resp.json()["route"] == "vector+sql"
