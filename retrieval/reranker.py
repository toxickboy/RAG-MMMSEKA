"""Cross-encoder re-ranking: joint query-document scoring of top-k candidates.

Bi-encoders score query/document independently for speed; a cross-encoder
scores them jointly for accuracy, applied only to the retrieved top-k.
"""

from __future__ import annotations

from hf_auth import hf_token_kwargs
from models import RetrievalHit

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """Reranks retrieved candidates with a cross-encoder model."""

    def __init__(self, model_name: str = DEFAULT_MODEL, top_k: int = 5):
        self.model_name = model_name
        self.top_k = top_k
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "Re-ranking requires `sentence-transformers`"
                ) from exc
            self._model = CrossEncoder(self.model_name, **hf_token_kwargs())
        return self._model

    def rerank(self, query: str, hits: list[RetrievalHit]) -> list[RetrievalHit]:
        """Re-score ``hits`` jointly with ``query`` and return the top ``top_k``."""
        if not hits:
            return []
        pairs = [(query, hit.text) for hit in hits]
        scores = list(self.model.predict(pairs, show_progress_bar=False))
        ranked = sorted(zip(scores, hits), key=lambda pair: pair[0], reverse=True)
        results = []
        for score, hit in ranked:
            hit.score = float(score)
            results.append(hit)
        return results[: self.top_k]
