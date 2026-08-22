"""Embedding generation with lazy-loaded sentence-transformers models."""

from __future__ import annotations

from typing import Callable

from hf_auth import hf_token_kwargs

DEFAULT_MODEL = "all-MiniLM-L6-v2"


class Embedder:
    """Wraps a SentenceTransformer, loading it on first use."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "Embeddings require `sentence-transformers`; "
                    "run `pip install -r requirements.txt`"
                ) from exc
            self._model = SentenceTransformer(self.model_name, **hf_token_kwargs())
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts, returning normalized float vectors."""
        if not texts:
            return []
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def dimension(self) -> int:
        get_dim = getattr(self.model, "get_embedding_dimension", None)
        if get_dim is None:  # newer sentence-transformers renamed the method
            get_dim = self.model.get_embedding_dimension
        return get_dim()


def make_embedder(model_name: str = DEFAULT_MODEL) -> Embedder:
    return Embedder(model_name)


EmbedFn = Callable[[list[str]], list[list[float]]]
