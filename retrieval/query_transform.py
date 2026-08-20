"""Query transformation for hard questions: expansion, multi-query, HyDE.

Each transform degrades gracefully to the original query when no LLM is
configured or an API call fails, so retrieval stays usable offline.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

_EXPAND_PROMPT = (
    "Rewrite the user's search query into a single search query that adds "
    "synonyms, alternate phrasings, product codes, and likely keywords, keeping "
    "the original intent. Return one query only."
)
_MULTI_PROMPT = (
    "Generate {n} distinct search queries that approach the user's question "
    "from different angles (different wording, different specificity, "
    "different relevant entities). Return one query per line, no numbering."
)
_HYDE_PROMPT = (
    "Write a hypothetical passage that would answer the user's question. "
    "It does not need to be factually accurate; it should resemble the style "
    "and vocabulary of a relevant document passage. Return only the passage."
)


class _Llm:
    """Lazy OpenAI-compatible client; returns None when unavailable."""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self._client = None

    @property
    def client(self):
        if self._client is None:
            if not (os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_BASE_URL")):
                return None
            try:
                from openai import OpenAI
            except ImportError:
                return None
            self._client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL"),
            )
        return self._client

    def complete(self, system: str, user: str, max_tokens: int = 200) -> str | None:
        client = self.client
        if client is None:
            return None
        try:
            response = client.chat.completions.create(
                model=self.model,
                temperature=0.7,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return None


@dataclass
class QueryTransformer:
    """Applies expansion, multi-query, and HyDE with offline fallbacks."""

    llm: _Llm | None = field(default_factory=_Llm)
    num_queries: int = 3

    def _complete(self, system: str, user: str, max_tokens: int) -> str | None:
        if self.llm is None:
            return None
        return self.llm.complete(system, user, max_tokens=max_tokens)

    def expand(self, query: str) -> str:
        """Return an expanded single query (identity offline)."""
        result = self._complete(_EXPAND_PROMPT, query, 150)
        return result or query

    def multi_query(self, query: str) -> list[str]:
        """Return several phrasings of the query (just the query offline)."""
        result = self._complete(_MULTI_PROMPT.format(n=self.num_queries), query, 300)
        if not result:
            return [query]
        variations = [
            line.strip(" -•").strip() for line in result.splitlines() if line.strip()
        ]
        return variations[: self.num_queries] or [query]

    def hyde(self, query: str) -> str:
        """Return a hypothetical document to embed (query itself offline)."""
        result = self._complete(_HYDE_PROMPT, query, 250)
        return result or query

    @staticmethod
    def dedupe(hits):
        """De-duplicate hits across multi-query results, keeping max score."""
        by_id: dict[str, object] = {}
        for hit in hits:
            existing = by_id.get(hit.chunk_id)
            if existing is None or hit.score > existing.score:
                by_id[hit.chunk_id] = hit
        return sorted(by_id.values(), key=lambda h: h.score, reverse=True)