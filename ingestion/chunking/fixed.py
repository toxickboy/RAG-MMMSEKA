"""Fixed-size chunking: naive baseline measured against the others."""

from __future__ import annotations

from uuid import uuid4

from models import Chunk
from .base import ChunkableDocument, Chunker, register_chunker


@register_chunker
class FixedSizeChunker(Chunker):
    """Splits plain text every ``size`` words with ``overlap`` word overlap."""

    name = "fixed"

    def __init__(self, size: int = 200, overlap: int = 30):
        if overlap >= size:
            raise ValueError("overlap must be smaller than size")
        self.size = size
        self.overlap = overlap

    def chunk(self, doc: ChunkableDocument) -> list[Chunk]:
        text = "\n".join(e.text for e in doc.elements)
        words = text.split()
        chunks: list[Chunk] = []
        start = 0
        while start < len(words):
            end = min(start + self.size, len(words))
            window = words[start:end]
            if not window:
                break
            chunks.append(
                Chunk(
                    id=f"chk_{uuid4().hex[:12]}",
                    document_id=doc.document.id,
                    text=" ".join(window),
                    chunker=self.name,
                )
            )
            if end == len(words):
                break
            start += self.size - self.overlap
        return chunks