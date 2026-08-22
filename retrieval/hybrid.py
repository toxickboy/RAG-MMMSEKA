"""Hybrid retrieval: dense (vector store) + sparse (BM25), fused via RRF.

BM25 catches exact-match terms (product codes, acronyms, numbers) that dense
embeddings miss; reciprocal rank fusion combines both rankings without
hand-tuning a weighting scheme.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Callable

from models import RetrievalHit
from store import VectorStore

RRF_K = 60

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Bm25Index:
    """Rank-BM25 index built over chunks; rebuilt by HybridRetriever on change."""

    def __init__(self, texts: list[str]):
        from rank_bm25 import BM25Okapi

        if not texts:
            raise ValueError("BM25 index requires at least one document")
        self._index = BM25Okapi([tokenize(t) for t in texts])

    def score(self, query: str) -> list[float]:
        return self._index.get_scores(tokenize(query))


class HybridRetriever:
    """Combines dense retrieval and BM25 with reciprocal rank fusion."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Callable[[list[str]], list[list[float]]],
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ):
        self.store = store
        self.embedder = embedder
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self._bm25: Bm25Index | None = None
        self._bm25_version: int | None = None

    def _get_bm25(self) -> Bm25Index:
        if self._bm25 is None or self._bm25_version != self.store.version:
            chunks = self.store.all_chunks()
            self._bm25 = Bm25Index([c.text for c in chunks])
            self._bm25_version = self.store.version
        return self._bm25

    def dense_search(
        self, query: str, top_k: int, filters: dict | None = None
    ) -> list[RetrievalHit]:
        vector = self.embedder([query])[0]
        return self.store.search(vector, top_k, filters=filters)

    def bm25_search(self, query: str, top_k: int) -> list[RetrievalHit]:
        chunks = self.store.all_chunks()
        if not chunks:
            return []
        index = self._get_bm25()
        scores = index.score(query)
        order = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )
        hits = []
        for i in order[:top_k]:
            if scores[i] <= 0:
                break
            chunk = chunks[i]
            hits.append(
                RetrievalHit(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    score=float(scores[i]),
                    page=chunk.page,
                    headings=chunk.headings,
                    metadata=chunk.metadata,
                )
            )
        return hits

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: dict | None = None,
        use_dense: bool = True,
        use_bm25: bool = True,
    ) -> list[RetrievalHit]:
        """Fuse dense + BM25 via RRF, returning fused scores as RetrievalHits."""
        dense_hits = self.dense_search(query, top_k * 2, filters) if use_dense else []
        bm25_hits = self.bm25_search(query, top_k * 2) if use_bm25 else []
        if not dense_hits and not bm25_hits:
            return []

        accumulated: dict[str, list] = {}

        def add(hits: list[RetrievalHit], weight: float) -> None:
            for rank, hit in enumerate(hits):
                entry = accumulated.setdefault(hit.chunk_id, [hit, 0.0])
                entry[1] += weight * (1.0 / (RRF_K + rank + 1))

        add(dense_hits, self.dense_weight)
        add(bm25_hits, self.bm25_weight)
        merged = sorted(accumulated.values(), key=lambda pair: pair[1], reverse=True)
        results = []
        for hit, score in merged:
            hit.score = score
            results.append(hit)
        return results[:top_k]


def rrf(rankings: list[list[RetrievalHit]], k: int = RRF_K) -> list[RetrievalHit]:
    """Generic reciprocal rank fusion over multiple rankings (for tests)."""
    accumulated: dict[str, list] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking):
            entry = accumulated.setdefault(hit.chunk_id, [hit, 0.0])
            entry[1] += 1.0 / (k + rank + 1)
    merged = sorted(accumulated.values(), key=lambda pair: pair[1], reverse=True)
    out = []
    for hit, score in merged:
        hit.score = score
        out.append(hit)
    return out
