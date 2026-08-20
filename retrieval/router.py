"""Query router: decides whether a question needs vector search, SQL, or both.

Heuristic classifier works offline; an LLM classifier (Anthropic-style prompt)
refines the decision when configured. SQL routing maps to metadata-filtered
search over structured fields in the same store.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

_STRUCTURED_TRIGGERS = [
    r"\bhow many\b",
    r"\btotal\b",
    r"\baverage\b",
    r"\b(sum|count|max|min)\b",
    r"\blist (all|every)\b",
    r"\bcompared? to\b",
    r"\bselect\b",
    r"\bsql\b",
    r"%(age|rate|share|growth)\b",
    r"\b(quarter|fiscal|year|month)\b",
    "revenue",
    "employees",
    "headcount",
    "salary",
    "budget",
    "price",
    "cost",
]

_ROUTE_PROMPT = (
    "Classify the user's question into one of: 'vector' (needs unstructured "
    "documents: reports, PDFs, chat), 'sql' (needs structured data lookups: "
    "totals, counts, aggregations, exact figures), or 'both'. "
    'Reply with JSON only: {"route": "vector"|"sql"|"both"}'
)


@dataclass
class RouteDecision:
    vector: bool
    sql: bool
    filters: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    @property
    def summary(self) -> str:
        routes = []
        if self.vector:
            routes.append("vector")
        if self.sql:
            routes.append("sql")
        return "+".join(routes) if routes else "none"


class Router:
    """Routes a question to vector search, SQL, or both."""

    def __init__(self, use_llm: bool = True):
        self.use_llm = use_llm

    def route(self, question: str) -> RouteDecision:
        llm_decision = self._route_llm(question) if self.use_llm else None
        if llm_decision is not None:
            return llm_decision
        return self._route_heuristic(question)

    def _route_llm(self, question: str) -> RouteDecision | None:
        if not (os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_BASE_URL")):
            return None
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL"),
            )
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.0,
                messages=[
                    {"role": "system", "content": _ROUTE_PROMPT},
                    {"role": "user", "content": question},
                ],
                max_tokens=30,
            )
            decision = json.loads(response.choices[0].message.content.strip())
            route = decision.get("route", "vector")
            return self._from_route(route, reason="llm")
        except Exception:
            return None

    def _route_heuristic(self, question: str) -> RouteDecision:
        lowered = question.lower()
        sql = any(re.search(pattern, lowered) for pattern in _STRUCTURED_TRIGGERS)
        vector = True
        reason = "heuristic"
        if not sql:
            reason = "heuristic: no structured signals"
        return RouteDecision(vector=vector, sql=sql, reason=reason)

    @staticmethod
    def _from_route(route: str, reason: str) -> RouteDecision:
        if route == "sql":
            return RouteDecision(vector=False, sql=True, reason=reason)
        if route == "both":
            return RouteDecision(vector=True, sql=True, reason=reason)
        return RouteDecision(vector=True, sql=False, reason=reason)