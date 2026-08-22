"""Tests for grounded answer generation."""

import json

from models import RetrievalHit, Source
from retrieval.generate import Answerer, GeneratedAnswer


def make_hits():
    return [
        RetrievalHit(
            chunk_id="c1",
            document_id="doc1",
            text="Revenue grew 12% in 2024.",
            score=0.9,
            source_path="report.pdf",
            page=3,
            headings=["Revenue"],
        ),
        RetrievalHit(
            chunk_id="c2",
            document_id="doc2",
            text="Headcount reached 305 employees.",
            score=0.7,
            source_path="hr.html",
        ),
    ]


def test_offline_answer_uses_top_hit_with_citation():
    answerer = Answerer()
    result = answerer.answer("How did revenue do?", make_hits())
    assert result.mode == "offline"
    assert "Revenue grew 12% in 2024." in result.answer
    assert result.citations == [1]
    assert len(result.sources) == 1
    assert result.sources[0].quote == "Revenue grew 12% in 2024."
    assert result.sources[0].page == 3
    assert result.sources[0].headings == ["Revenue"]


def test_offline_answer_with_no_hits():
    result = Answerer().answer("missing", [])
    assert "could not find" in result.answer
    assert result.sources == []


class StubClient:
    def __init__(self, raw: str):
        self._raw = raw

    @property
    def chat(self):
        class Completions:
            def __init__(self, raw):
                self._raw = raw

            def create(self, **kwargs):
                class Msg:
                    content = self._raw

                class Choice:
                    message = Msg()

                class Resp:
                    choices = [Choice()]

                return Resp()

        class Chat:
            completions = Completions(self._raw)

        return Chat()


def test_llm_answer_maps_citations_to_sources(monkeypatch):
    raw = json.dumps(
        {
            "answer": "Revenue grew 12% [1] and headcount is 305 [2].",
            "citations": [1, 2],
            "unsupported_claims": ["Profit doubled."],
        }
    )
    answerer = Answerer()
    answerer._client = StubClient(raw)
    result = answerer.answer("gimme numbers", make_hits())
    assert result.mode == "llm"
    assert result.answer.startswith("Revenue grew")
    assert result.citations == [1, 2]
    assert result.unsupported_claims == ["Profit doubled."]
    assert [s.chunk_id for s in result.sources] == ["c1", "c2"]
    assert all(isinstance(s, Source) for s in result.sources)


def test_llm_answer_falls_back_on_bad_json(monkeypatch):
    answerer = Answerer()
    answerer._client = StubClient("not json {")
    result = answerer.answer("q", make_hits())
    assert result.mode == "offline"
    assert isinstance(result, GeneratedAnswer)


def test_extractive_answer_selects_relevant_sentence_with_citation():
    result = Answerer().answer("How did revenue perform?", make_hits())
    assert result.mode == "offline"
    assert "Revenue grew 12% in 2024." in result.answer
    assert "305 employees" not in result.answer
    assert result.citations == [1]
    assert [s.chunk_id for s in result.sources] == ["c1"]


def test_extractive_answer_flags_unsupported_question():
    hits = make_hits()
    result = Answerer().answer("What is the CEO's middle name?", hits)
    assert result.mode == "offline"
    assert "could not find evidence" in result.answer
    assert result.sources == []
    assert result.unsupported_claims != []
    assert result.citations == []