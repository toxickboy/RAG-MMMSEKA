"""Tests for the structured/unstructured query router."""

from retrieval.router import Router, RouteDecision


def test_routes_unstructured_questions_to_vector():
    decision = Router(use_llm=False).route("What does the annual report say about future plans?")
    assert decision.vector is True
    assert decision.sql is False


def test_routes_aggregation_questions_to_sql():
    decision = Router(use_llm=False).route("How many employees does Acme Corp have in total?")
    assert decision.vector is True
    assert decision.sql is True
    assert decision.summary == "vector+sql"


def test_routes_figure_questions_to_sql_only_signal():
    decision = Router(use_llm=False).route("What was total revenue compared to last year?")
    assert decision.sql is True


def test_routes_sql_syntax_to_sql():
    decision = Router(use_llm=False).route("SELECT * FROM revenue WHERE year = 2024")
    assert decision.sql is True


def test_route_decision_defaults():
    d = RouteDecision(vector=True, sql=False)
    assert d.summary == "vector"


def test_router_from_route_helper():
    assert Router._from_route("sql", "t").sql is True
    assert Router._from_route("sql", "t").vector is False
    both = Router._from_route("both", "t")
    assert both.vector and both.sql
    vec = Router._from_route("vector", "t")
    assert vec.vector and not vec.sql