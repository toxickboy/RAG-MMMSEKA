"""Core data models shared across ingestion, retrieval, and evaluation."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    PDF = "pdf"
    HTML = "html"
    CHAT = "chat"
    MARKDOWN = "markdown"
    STRUCTURED = "structured"


class Document(BaseModel):
    """A parsed source document before chunking."""

    id: str
    source_path: str
    source_type: SourceType
    title: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class Element(BaseModel):
    """A structure-preserving unit produced by a parser (heading, table, figure...)."""

    kind: str = "paragraph"  # paragraph | heading | table | figure | list
    text: str
    level: Optional[int] = None  # heading level, if any
    page: Optional[int] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A single unit of text to be embedded and retrieved."""

    id: str
    document_id: str
    text: str
    chunker: str = ""
    parent_id: Optional[str] = None  # hierarchical chunking: id of parent chunk
    source_path: str = ""
    headings: list[str] = Field(default_factory=list)
    page: Optional[int] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalHit(BaseModel):
    """One retrieved chunk with provenance, before generation."""

    chunk_id: str
    document_id: str
    text: str
    score: float
    source_path: str = ""
    source_type: str = ""
    page: Optional[int] = None
    headings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Source(BaseModel):
    """Exact provenance attached to a generated answer."""

    document_id: str
    source_path: str
    chunk_id: str = ""
    page: Optional[int] = None
    headings: list[str] = Field(default_factory=list)
    quote: str = Field(description="Exact chunk text the claim is grounded in")


class EvalItem(BaseModel):
    """One evaluation example for RAGAS."""

    question: str
    ground_truth: str
    contexts: list[str] = Field(default_factory=list)
    answer: str = ""
    id: Optional[str] = None


class QueryRequest(BaseModel):
    question: str
    top_k: int = 10
    rerank: bool = False
    use_hybrid: bool = True
    query_expansion: bool = True
    multi_query: bool = False
    hyde: bool = False
    filters: dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    question: str
    answer: str
    route: str = ""
    mode: str = ""
    sources: list[Source] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    hits: list[RetrievalHit] = Field(default_factory=list)
