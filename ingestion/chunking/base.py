"""Chunker base class and registry for head-to-head benchmarking."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

from models import Chunk, Document, Element


@dataclass
class ChunkableDocument:
    """A parsed document ready for chunking (keeps element-level structure)."""

    document: Document
    elements: list[Element] = field(default_factory=list)


class Chunker(abc.ABC):
    """Splits a parsed document into retrieval-ready Chunks."""

    name: str = "base"

    @abc.abstractmethod
    def chunk(self, doc: ChunkableDocument) -> list[Chunk]:
        raise NotImplementedError


CHUNKER_REGISTRY: dict[str, type[Chunker]] = {}


def register_chunker(cls: type[Chunker]) -> type[Chunker]:
    CHUNKER_REGISTRY[cls.name] = cls
    return cls


def get_chunker(name: str, **kwargs) -> Chunker:
    if name not in CHUNKER_REGISTRY:
        raise ValueError(
            f"Unknown chunker {name!r}; available: {sorted(CHUNKER_REGISTRY)}"
        )
    return CHUNKER_REGISTRY[name](**kwargs)