"""Grounded answer generation with exact citations and claim verification.

Answers are produced strictly from retrieved chunks; every claim is mapped to
its source quote, and claims not supported by the context are surfaced
separately instead of being silently included.
"""

from __future__ import annotations

import json
import os
import re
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

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_MIN_RELEVANCE = 0.08  # below this query-sentence overlap, treat as "no evidence"
_MAX_ANSWER_SENTENCES = 4
_MAX_ANSWER_CHARS = 600
_STOPWORDS = frozenset(
    {
        "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
        "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
        "have", "has", "had", "the", "a", "an", "and", "or", "but", "of", "to",
        "in", "on", "at", "for", "with", "by", "from", "as", "can", "could",
        "would", "should", "will", "may", "might", "it", "its", "this", "that",
    }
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
            return self._offline_answer(query, hits)
        try:
            return self._llm_answer(client, query, hits)
        except Exception:
            return self._offline_answer(query, hits)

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
    def _offline_answer(query: str, hits: list[RetrievalHit]) -> GeneratedAnswer:
        """Extractive QA: rank candidate sentences by query-term overlap.

        No LLM required: selects the most relevant sentences from the top-k
        hits, assembles a concise answer with per-sentence citations, and flags
        when the corpus has no supporting evidence for the question.
        """
        query_tokens = {
            t for t in _TOKEN_RE.findall(query.lower()) if t not in _STOPWORDS
        }
        if not query_tokens:
            query_tokens = set(_TOKEN_RE.findall(query.lower()))
        candidates: list[tuple[float, int, int, str]] = []  # (score, hit_idx, sent_idx, text)
        for hit_idx, hit in enumerate(hits):
            for sent_idx, sentence in enumerate(_SENTENCE_RE.split(hit.text)):
                tokens = _TOKEN_RE.findall(sentence.lower())
                if len(tokens) < 3:
                    continue
                overlap = sum(1 for t in tokens if t in query_tokens)
                if overlap == 0:
                    continue
                score = overlap / (len(tokens) ** 0.5) * (1.0 / (hit_idx + 1))
                candidates.append((score, hit_idx, sent_idx, " ".join(sentence.split())))

        candidates.sort(key=lambda c: c[0], reverse=True)
        if not candidates or candidates[0][0] < _MIN_RELEVANCE:
            return GeneratedAnswer(
                answer="I could not find evidence in the ingested documents to "
                "answer this question. Try rephrasing, or ingest more material.",
                sources=[],
                unsupported_claims=[query],
                mode="offline",
            )

        selected: list[tuple[float, int, str]] = []
        total_chars = 0
        for score, hit_idx, _, text in candidates:
            if total_chars + len(text) > _MAX_ANSWER_CHARS:
                continue
            if all(text != s for _, _, s in selected):
                selected.append((score, hit_idx, text))
                total_chars += len(text)
            if len(selected) >= _MAX_ANSWER_SENTENCES:
                break

        selected.sort(key=lambda c: c[1])  # present in retrieval order for readability
        answer_parts = [f"{text} [{hit_idx + 1}]" for _, hit_idx, text in selected]
        used_indices = sorted({hit_idx for _, hit_idx, _ in selected})
        sources = [Answerer._to_source(hits[i], i + 1) for i in used_indices]
        return GeneratedAnswer(
            answer=" ".join(answer_parts),
            sources=sources,
            citations=[i + 1 for i in used_indices],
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