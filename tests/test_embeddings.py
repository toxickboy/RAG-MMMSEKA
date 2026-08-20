"""Tests for embedder, contextual retrieval, and vector stores."""

import pytest

from ingestion.embeddings import (
    MetadataContextualizer,
    contextualize_text,
    make_embedder,
)
from models import Chunk, Document, SourceType
from store import InMemoryStore, PgVectorStore, QdrantStore, get_store


def make_chunk(text="Revenue grew 12% this quarter.", chunk_id="chk_1") -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id="doc_1",
        text=text,
        chunker="test",
        headings=["Finance", "Revenue"],
        page=3,
        metadata={"custom": "x"},
    )


def make_doc() -> Document:
    return Document(
        id="doc_1",
        source_path="report.pdf",
        source_type=SourceType.PDF,
        title="Annual Report 2024",
    )


def test_metadata_contextualizer_builds_prefix():
    ctx = MetadataContextualizer()
    prefix = ctx.context(make_doc(), make_chunk())
    assert "Annual Report 2024" in prefix
    assert "Finance" in prefix


def test_contextualize_text_prepends_prefix():
    chunk = make_chunk()
    out = contextualize_text(make_doc(), chunk, MetadataContextualizer())
    assert out.startswith("This")
    assert chunk.text in out
    assert out != chunk.text


def test_in_memory_store_roundtrip():
    store = InMemoryStore()
    chunk = make_chunk()
    store.upsert(chunk, [1.0, 0.0, 0.0])
    store.upsert(make_chunk("Unrelated topic entirely.", chunk_id="chk_2"), [0.0, 1.0, 0.0])
    hits = store.search([0.9, 0.1, 0.0], top_k=5)
    assert hits[0].chunk_id == "chk_1"
    assert hits[0].headings == ["Finance", "Revenue"]
    assert hits[0].page == 3
    assert store.count() == 2
    store.clear()
    assert store.count() == 0


def test_in_memory_store_filters():
    store = InMemoryStore()
    store.upsert(make_chunk(), [1.0, 0.0, 0.0])
    assert store.search([1.0, 0.0, 0.0], top_k=5) != []
    assert store.search([1.0, 0.0, 0.0], top_k=5, filters={"custom": "nope"}) == []


def test_get_store_kinds():
    assert isinstance(get_store("memory"), InMemoryStore)
    assert isinstance(get_store("pgvector"), PgVectorStore)
    assert isinstance(get_store("qdrant"), QdrantStore)
    with pytest.raises(ValueError):
        get_store("bogus")


def test_embedder_shapes(tmp_path):
    sentence_transformers = pytest.importorskip("sentence_transformers")
    embedder = make_embedder("all-MiniLM-L6-v2")
    assert embedder.dimension() == 384
    vectors = embedder.embed(["hello world", "another text"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 384