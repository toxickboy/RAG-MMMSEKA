"""FastAPI serving layer: health, ingest, and grounded query endpoints."""

from __future__ import annotations

import os

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router as api_router
from hf_auth import configure_hf_auth
from store import get_store


def _cors_origins() -> list[str]:
    origins = os.getenv(
        "RAG_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    return [origin.strip() for origin in origins.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_hf_auth()
    get_pipeline()
    yield


configure_hf_auth()
app = FastAPI(title="RAG-MMMSEKA", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(api_router)


_pipeline = None


def get_pipeline():
    """Build (or fetch) the shared retrieval pipeline singleton."""
    global _pipeline
    if _pipeline is None:
        configure_hf_auth()
        from ingestion.embeddings import make_embedder
        from retrieval.generate import Answerer
        from retrieval.hybrid import HybridRetriever
        from retrieval.query_transform import QueryTransformer
        from retrieval.reranker import CrossEncoderReranker
        from retrieval.router import Router

        store_kind = os.getenv("RAG_STORE", "memory")
        embedder = make_embedder(os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
        store = get_store(store_kind, dim=embedder.dimension())
        _pipeline = {
            "store": store,
            "embedder": embedder,
            "retriever": HybridRetriever(store, embedder.embed),
            "reranker": CrossEncoderReranker(),
            "answerer": Answerer(),
            "router": Router(),
            "transformer": QueryTransformer(),
        }
    return _pipeline


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
