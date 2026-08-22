"""Semantic chunking: break on embedding-similarity drops between sentences."""

from __future__ import annotations

import math
import re
from typing import Callable
from uuid import uuid4

from hf_auth import hf_token_kwargs
from models import Chunk
from .base import ChunkableDocument, Chunker, register_chunker

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


@register_chunker
class SemanticChunker(Chunker):
    """Groups consecutive sentences; starts a new chunk where similarity dips.

    Requires ``sentence-transformers`` at runtime (embedded lazily).
    """

    name = "semantic"

    def __init__(
        self,
        threshold: float = 0.6,
        min_size: int = 3,
        max_size: int = 20,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.threshold = threshold
        self.min_size = min_size
        self.max_size = max_size
        self.embed_fn = embed_fn
        self.model_name = model_name

    def chunk(self, doc: ChunkableDocument) -> list[Chunk]:
        text = "\n".join(e.text for e in doc.elements)
        sentences = [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]
        if not sentences:
            return []

        embeddings = self._embed_fn()(sentences)
        chunks: list[Chunk] = []
        current: list[str] = []
        for i, sentence in enumerate(sentences):
            current.append(sentence)
            if len(current) >= self.max_size:
                self._flush(doc, current, chunks)
                continue
            if len(current) >= self.min_size and i < len(sentences) - 1:
                if _cosine(embeddings[i], embeddings[i + 1]) < self.threshold:
                    self._flush(doc, current, chunks)
        self._flush(doc, current, chunks)
        return chunks

    def _flush(
        self,
        doc: ChunkableDocument,
        current: list[str],
        chunks: list[Chunk],
    ) -> None:
        if not current:
            return
        chunks.append(
            Chunk(
                id=f"chk_{uuid4().hex[:12]}",
                document_id=doc.document.id,
                text=" ".join(current),
                chunker=self.name,
            )
        )
        current.clear()

    def _embed_fn(self) -> Callable[[list[str]], list[list[float]]]:
        if self.embed_fn is not None:
            return self.embed_fn
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Semantic chunking requires `sentence-transformers`"
            ) from exc
        model = SentenceTransformer(self.model_name, **hf_token_kwargs())

        def embed(texts: list[str]) -> list[list[float]]:
            return model.encode(texts, normalize_embeddings=True).tolist()

        return embed
