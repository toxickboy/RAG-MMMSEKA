"""Parser base class and registry for structure-preserving extraction."""

from __future__ import annotations

import abc
from pathlib import Path

from models import Document, Element


class Parser(abc.ABC):
    """Extracts structure-preserving elements from one source file."""

    @abc.abstractmethod
    def parse(self, path: Path) -> tuple[Document, list[Element]]:
        """Parse ``path`` into a Document plus ordered Elements."""
        raise NotImplementedError


EXTENSION_TO_PARSER: dict[str, str] = {
    ".pdf": "pdf",
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "chat",
    ".jsonl": "chat",
}


def register_parser(source_type: str):
    """Class decorator registering a Parser subclass by source type."""

    def _decorator(cls: type[Parser]) -> type[Parser]:
        PARSER_REGISTRY[source_type] = cls
        return cls

    return _decorator


PARSER_REGISTRY: dict[str, type[Parser]] = {}


def get_parser(source_type: str) -> Parser:
    if source_type not in PARSER_REGISTRY:
        raise ValueError(f"No parser registered for source type {source_type!r}")
    return PARSER_REGISTRY[source_type]()


def parse_file(path: str | Path) -> tuple[Document, list[Element]]:
    """Dispatch to the right parser by file extension."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"No such file: {p}")
    source_type = EXTENSION_TO_PARSER.get(p.suffix.lower())
    if source_type is None:
        raise ValueError(f"Unsupported file extension: {p.suffix}")
    return get_parser(source_type).parse(p)
