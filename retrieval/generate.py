"""Grounded answer generation with exact citations and claim verification.

Answers are produced strictly from retrieved chunks; every claim is mapped to
its source quote, and claims not supported by the context are surfaced
separately instead of being silently included.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from models import RetrievalHit, Source

_ANSWER_PROMPT = (
    "You are an enterprise knowledge assistant. Answer the user's question "
    "using ONLY the provided context passages. Number each source [1], [2], ... "
    "in order of relevance. Cite the exact numbers of the passages you use. "
    "Return JSON only with three fields: "
    '"answer" (the answer with inline citations like [1]), '
    '"citations" (list of passage numbers used), '
    '"unsupported_claims" (list of claims the user might expect but the context '
    'does NOT support; empty list if none). Do not invent facts.'
)


@dataclass
class GeneratedAnswer:
    answer: str
    sources: list[Source] = field(default_factory=list)
    citations: list[int] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    mode: str = "llm"  # "llm" | "offline"


class Answerer:
    """Generates grounded answers from retrieved hits, with offline fallback."""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self._client = None

    def _get_client(self):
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

    def answer(self, query: str, hits: list[RetrievalHit]) -> GeneratedAnswer:
        if not hits:
            return GeneratedAnswer(
                answer="I could not find relevant context to answer this.",
                sources=[],
                mode="offline",
            )
        client = self._get_client()
        if client is None:
            return self._offline_answer(hits)
        try:
            return self._llm_answer(client, query, hits)
        except Exception:
            return self._offline_answer(hits)

    def _llm_answer(
        self, client, query: str, hits: list[RetrievalHit]
    ) -> GeneratedAnswer:
        context = "\n\n".join(f"[{i + 1}] {hit.text}" for i, hit in enumerate(hits))
        response = client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": _ANSWER_PROMPT},
                {"role": "user", "content": f"Question: {query}\n\n{context}"},
            ],
            max_tokens=500,
        )
        raw = response.choices[0].message.content.strip()
        parsed = json.loads(raw)
        answer = parsed.get("answer", "")
        citations = [int(c) for c in parsed.get("citations", [])]
        sources = [self._to_source(hit, i + 1) for i, hit in enumerate(hits) if (i + 1) in citations]
        unsupported = [str(c) for c in parsed.get("unsupported_claims", [])]
        return GeneratedAnswer(
            answer=answer,
            sources=sources,
            citations=citations,
            unsupported_claims=unsupported,
        )

    @staticmethod
    def _offline_answer(hits: list[RetrievalHit]) -> GeneratedAnswer:
        top = hits[0]
        return GeneratedAnswer(
            answer=f"[1] {top.text}",
            sources=[Answerer._to_source(top, 1)],
            citations=[1],
            mode="offline",
        )

    @staticmethod
    def _to_source(hit: RetrievalHit, index: int) -> Source:
        return Source(
            document_id=hit.document_id,
            source_path=hit.source_path or "",
            chunk_id=hit.chunk_id,
            page=hit.page,
            headings=hit.headings,
            quote=hit.text,
        )