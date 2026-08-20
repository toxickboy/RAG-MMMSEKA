"""API routes: ingest documents and answer grounded questions."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from models import QueryRequest, QueryResponse
from store import VectorStore

router = APIRouter()


class IngestRequest(BaseModel):
    path: str
    chunker: str = "recursive"
    store: str = "auto"
    use_contextual: bool = True


class HealthResponse(BaseModel):
    status: str
    store_count: int
    store_kind: str


def _pipeline() -> dict[str, Any]:
    from api.main import get_pipeline

    return get_pipeline()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    pipeline = _pipeline()
    return HealthResponse(
        status="ok",
        store_count=pipeline["store"].count(),
        store_kind=pipeline["store"].__class__.__name__,
    )


@router.post("/ingest")
def ingest(request: IngestRequest) -> dict:
    from ingestion.run import ingest as run_ingest

    pipeline = _pipeline()
    store = None
    store_kind = request.store
    if request.store == "auto":
        store = pipeline["store"]
        store_kind = "auto"
    try:
        return run_ingest(
            request.path,
            chunker_name=request.chunker,
            store_kind=store_kind,
            use_contextual=request.use_contextual,
            store=store,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    pipeline = _pipeline()
    retriever = pipeline["retriever"]
    transformer = pipeline.get("transformer")
    router = pipeline["router"]

    route = router.route(request.question)
    filters = request.filters or None

    query_text = request.question
    if request.query_expansion and transformer is not None:
        query_text = transformer.expand(query_text)

    queries = [query_text]
    if request.multi_query and transformer is not None:
        queries = transformer.multi_query(query_text)

    all_hits = []
    for q in queries:
        hits = retriever.search(
            q,
            top_k=request.top_k,
            filters=filters,
            use_dense=True,
            use_bm25=request.use_hybrid,
        )
        all_hits.extend(hits)
    hits = transformer.dedupe(all_hits) if transformer is not None else _dedupe(all_hits)

    if request.hyde and transformer is not None:
        hyde_text = transformer.hyde(request.question)
        hyde_hits = retriever.search(
            hyde_text, top_k=request.top_k, filters=filters, use_bm25=True
        )
        hits = transformer.dedupe(hits + hyde_hits)

    if request.rerank and hits:
        hits = pipeline["reranker"].rerank(request.question, hits)

    answer = pipeline["answerer"].answer(request.question, hits[:request.top_k])
    return QueryResponse(
        question=request.question,
        answer=answer.answer,
        route=route.summary,
        mode=answer.mode,
        sources=answer.sources,
        unsupported_claims=answer.unsupported_claims,
        hits=hits[:request.top_k],
    )


def _dedupe(hits) -> list:
    by_id: dict[str, object] = {}
    for hit in hits:
        existing = by_id.get(hit.chunk_id)
        if existing is None or hit.score > existing.score:
            by_id[hit.chunk_id] = hit
    return sorted(by_id.values(), key=lambda h: h.score, reverse=True)