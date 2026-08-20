"""Contextual retrieval: LLM-generated prefix that disambiguates each chunk.

Implements the Anthropic contextual-retrieval technique: before embedding, each
chunk gets a short standalone description derived from the document it came
from. Falls back to metadata-derived prefixes when no LLM is configured.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from models import Chunk, Document

_METADATA_PROMPT = (
    "You are helping make text chunks self-contained for retrieval. "
    "Write a concise prefix (1-2 sentences, no more than 50 words) that places "
    "the chunk in context. Describe what document it comes from, what section "
    "it belongs to, and disambiguate any pronouns or implicit references. "
    "Use only information present in the chunk or document. "
    "Return only the prefix text, nothing else."
)


class Contextualizer:
    """Produces a short context prefix for a chunk."""

    def context(self, document: Document, chunk: Chunk) -> str:
        raise NotImplementedError


@dataclass
class MetadataContextualizer(Contextualizer):
    """Zero-dependency fallback: title + nearest headings as prefix."""

    def context(self, document: Document, chunk: Chunk) -> str:
        bits: list[str] = []
        if document.title:
            bits.append(f"This {document.source_type} is titled \"{document.title}\".")
        if chunk.headings:
            bits.append("Section: " + " > ".join(chunk.headings) + ".")
        if chunk.page is not None:
            bits.append(f"From page {chunk.page}.")
        return " ".join(bits).strip()


@dataclass
class LLMContextualizer(Contextualizer):
    """Contextual prefix via an OpenAI-compatible chat model."""

    model: str = "gpt-4o-mini"
    client: object = field(default=None, repr=False)  # openai.OpenAI

    def __post_init__(self):
        if self.client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "LLM contextualization requires `openai`; "
                    "run `pip install -r requirements.txt`"
                ) from exc
            self.client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL"),
            )

    def context(self, document: Document, chunk: Chunk) -> str:
        source = self._source_blurb(document, chunk)
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": _METADATA_PROMPT},
                {
                    "role": "user",
                    "content": f"Document context:\n{source}\n\n"
                    f"Chunk to contextualize:\n{chunk.text}",
                },
            ],
            max_tokens=120,
        )
        return response.choices[0].message.content.strip()

    @staticmethod
    def _source_blurb(document: Document, chunk: Chunk) -> str:
        bits: list[str] = [document.title or document.source_path]
        if chunk.headings:
            bits.append("Heading path: " + " > ".join(chunk.headings))
        if chunk.page is not None:
            bits.append(f"Page {chunk.page}")
        return "; ".join(bits)


def build_contextualizer() -> Contextualizer:
    """Pick LLM-based contextualizer when configured, else metadata fallback."""
    if os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_BASE_URL"):
        return LLMContextualizer()
    return MetadataContextualizer()


def contextualize_text(
    document: Document, chunk: Chunk, contextualizer: Contextualizer
) -> str:
    """Return base chunk text with its context prefix prepended."""
    try:
        prefix = contextualizer.context(document, chunk)
        if not prefix:
            return chunk.text
        return f"{prefix}\n{chunk.text}"
    except Exception as exc:  # LLM down / bad key: degrade to metadata prefix
        import warnings

        warnings.warn(f"Contextualizer failed ({exc}); using metadata fallback")
        prefix = MetadataContextualizer().context(document, chunk)
        if not prefix:
            return chunk.text
        return f"{prefix}\n{chunk.text}"