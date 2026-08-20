"""Hierarchical chunking: small child chunks grouped under section-level parents.

Parents carry the full section text (retrieval at the parent level); children
provide fine-grained recall with a ``parent_id`` link for context expansion.
"""

from __future__ import annotations

from uuid import uuid4

from models import Chunk
from .base import ChunkableDocument, Chunker, register_chunker


@register_chunker
class HierarchicalChunker(Chunker):
    """Groups consecutive element texts into child chunks, then parent chunks.

    Children are soft-capped at ``child_size`` words; parents aggregate until
    ``parent_size`` words, resetting on headings.
    """

    name = "hierarchical"

    def __init__(self, child_size: int = 100, parent_size: int = 800):
        self.child_size = child_size
        self.parent_size = parent_size

    def chunk(self, doc: ChunkableDocument) -> list[Chunk]:
        children: list[list[str]] = []
        for element in doc.elements:
            for sentence in _split_sentences(element.text):
                if not children or _word_count(children[-1]) >= self.child_size:
                    children.append([])
                children[-1].append(sentence)

        parents: list[Chunk] = []
        current_parent: list[str] = []
        parent_of: list[Chunk | None] = []
        current_parent_chunk: Chunk | None = None
        for element in doc.elements:
            if element.kind == "heading":
                if current_parent:
                    current_parent_chunk = self._make_parent(doc, current_parent)
                    parents.append(current_parent_chunk)
                    current_parent = []
                continue
            text = " ".join(e for e in [element.text] if e.strip())
            if not text:
                continue
            for sentence in _split_sentences(text):
                current_parent.append(sentence)
                if _word_count(current_parent) >= self.parent_size:
                    current_parent_chunk = self._make_parent(doc, current_parent)
                    parents.append(current_parent_chunk)
                    current_parent = []
        if current_parent:
            parents.append(self._make_parent(doc, current_parent))

        chunks: list[Chunk] = []
        for child in children:
            chunk = Chunk(
                id=f"chk_{uuid4().hex[:12]}",
                document_id=doc.document.id,
                text=" ".join(child),
                chunker=self.name,
            )
            chunks.append(chunk)
            parent_of.append(chunk)
        if parents:
            for child in parent_of:
                child.parent_id = parents[-1].id
        chunks.extend(parents)
        return chunks

    @staticmethod
    def _make_parent(doc: ChunkableDocument, sentences: list[str]) -> Chunk:
        return Chunk(
            id=f"chk_{uuid4().hex[:12]}",
            document_id=doc.document.id,
            text=" ".join(sentences),
            chunker="hierarchical",
            metadata={"is_parent": True},
        )


def _split_sentences(text: str) -> list[str]:
    import re

    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def _word_count(sentences: list[str]) -> int:
    return sum(len(s.split()) for s in sentences)