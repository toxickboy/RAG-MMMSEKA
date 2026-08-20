"""Recursive chunking: split on natural boundaries (headings, paragraphs, sentences)."""

from __future__ import annotations

from uuid import uuid4

from langchain_text_splitters import RecursiveCharacterTextSplitter

from models import Chunk
from .base import ChunkableDocument, Chunker, register_chunker

_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""]


@register_chunker
class RecursiveChunker(Chunker):
    """LangChain recursive splitter over element text, keeping heading context."""

    name = "recursive"

    def __init__(self, size: int = 500, overlap: int = 50):
        self.size = size
        self.overlap = overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            separators=_SEPARATORS,
        )

    def chunk(self, doc: ChunkableDocument) -> list[Chunk]:
        headings: list[str] = []
        parts: list[tuple[str, list[str]]] = []
        for element in doc.elements:
            if element.kind == "heading":
                headings.append(element.text)
            text = element.text.strip()
            if text:
                parts.append((text, list(headings)))

        chunks: list[Chunk] = []
        for text, context_headings in parts:
            for piece in self._splitter.split_text(text):
                piece = piece.strip()
                if not piece:
                    continue
                chunks.append(
                    Chunk(
                        id=f"chk_{uuid4().hex[:12]}",
                        document_id=doc.document.id,
                        text=piece,
                        chunker=self.name,
                        headings=context_headings,
                        metadata={"source_index": len(chunks)},
                    )
                )
        return chunks