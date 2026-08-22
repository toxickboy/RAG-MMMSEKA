"""Tests for hybrid retrieval, re-ranking, and query transformation."""

import pytest

from models import Chunk
from retrieval.hybrid import HybridRetriever, rrf
from retrieval.query_transform import QueryTransformer
from retrieval.reranker import CrossEncoderReranker
from store import InMemoryStore

# Keyword-rich chunks: BM25 must win on exact terms, dense on semantics.
CHUNKS = [
    ("chk_1", "The product code is ACME-4711, valid until 2026."),
    ("chk_2", "Quantum computing revenue grew by 12 percent in fiscal 2024."),
    ("chk_3", "Headcount increased from 210 to 305 employees during the year."),
    ("chk_4", "The sky is blue and the grass is green on a sunny day."),
]


def build_store() -> InMemoryStore:
    store = InMemoryStore()
    # Tiny bag-of-words embeddings so cosine reflects lexical overlap.
    vocab = sorted({w for _, t in CHUNKS for w in t.lower().split()})
    for chunk_id, text in CHUNKS:
        vec = [1.0 if w in text.lower() else 0.0 for w in vocab]
        store.upsert(
            Chunk(id=chunk_id, document_id="doc", text=text, chunker="test"),
            vec,
        )
    return store


def fake_embedder(texts):
    vocab = sorted({w for _, t in CHUNKS for w in t.lower().split()})
    out = []
    for text in texts:
        words = {w for w in text.lower().split()}
        out.append([1.0 if w in words else 0.0 for w in vocab])
    return out


def test_bm25_catches_exact_terms_dense_misses():
    store = build_store()
    retriever = HybridRetriever(store, fake_embedder)
    dense = retriever.dense_search("ACME-4711", top_k=4)
    bm25 = retriever.bm25_search("ACME-4711", top_k=4)
    # Dense bag-of-words with no shared words scores everything 0; BM25 ranks it.
    assert bm25[0].chunk_id == "chk_1"
    assert all(h.score == 0.0 for h in dense)
    assert bm25[0].score > 0.0


def test_hybrid_search_empty_store_returns_no_hits():
    store = InMemoryStore()
    retriever = HybridRetriever(store, lambda texts: [[0.0] for _ in texts])
    assert retriever.bm25_search("anything", top_k=4) == []
    assert retriever.search("anything", top_k=4) == []


def test_hybrid_fusion_ranks_relevant_first():
    store = build_store()
    retriever = HybridRetriever(store, fake_embedder)
    hits = retriever.search("fiscal revenue growth 12 percent", top_k=4)
    assert hits
    assert hits[0].chunk_id == "chk_2"
    assert len(hits) == 4
    # dense-only tie-break would be ambiguous; fusion still surfaces chk_2
    assert hits[0].score > hits[-1].score


def test_hybrid_rebuilds_bm25_after_ingest():
    store = build_store()
    retriever = HybridRetriever(store, fake_embedder)
    before = retriever.bm25_search("brand-new-token-xyz", top_k=2)
    assert before == []
    store.upsert(
        Chunk(id="chk_5", document_id="doc", text="brand-new-token-xyz ships now."),
        [0.0] * 40,
    )
    after = retriever.bm25_search("brand-new-token-xyz", top_k=2)
    assert after and after[0].chunk_id == "chk_5"


def test_rrf_merges_rankings():
    from models import RetrievalHit

    mk = lambda cid, text: RetrievalHit(chunk_id=cid, document_id="d", text=text, score=0.0)
    a = [mk("x", "a"), mk("y", "b")]
    b = [mk("y", "b"), mk("z", "c")]
    merged = rrf([a, b], k=60)
    assert merged[0].chunk_id == "y"
    assert [h.chunk_id for h in merged] == ["y", "x", "z"]


def test_query_transform_fallbacks_offline():
    transformer = QueryTransformer()
    transformer.llm = None  # force offline path
    assert transformer.expand("q") == "q"
    assert transformer.multi_query("q") == ["q"]
    assert transformer.hyde("q") == "q"


def test_query_transform_with_stub_llm():
    class StubLlm:
        def complete(self, system, user, max_tokens=200):
            return "stub answer"

    transformer = QueryTransformer(llm=StubLlm(), num_queries=2)
    assert transformer.expand("q") == "stub answer"
    assert transformer.multi_query("q") == ["stub answer"]
    assert transformer.hyde("q") == "stub answer"


def test_reranker_reranks_and_trims_to_top_k():
    from models import RetrievalHit

    class FakeModel:
        def predict(self, pairs, show_progress_bar=False):
            # Score each hit proportionally to its current order (reversed)
            return [len(pairs) - i for i in range(len(pairs))]

    reranker = CrossEncoderReranker(top_k=2)
    reranker._model = FakeModel()
    hits = [
        RetrievalHit(chunk_id=f"c{i}", document_id="d", text=f"text {i}", score=0.0)
        for i in range(4)
    ]
    result = reranker.rerank("some query", hits)
    assert len(result) == 2
    assert result[0].chunk_id == "c0"
    assert result[0].score == 4.0
    assert all(h.score > 0 for h in result)
