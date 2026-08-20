"""RAGAS-based evaluation: faithfulness, answer relevance, context precision/recall.

Builds a RAGAS dataset from ``eval_dataset/`` by running the full pipeline
(ingest -> hybrid retrieve -> grounded answer) per question, then scores the
results against the curated ground truths.

Requires an LLM/evaluator configuration (RAGAS delegates scoring to an LLM);
prints the metric table at the end.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).parent / "eval_dataset"


def load_items() -> list[dict]:
    items = []
    for line in (EVAL_DIR / "items.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def run_pipeline(embedder_model: str = "all-MiniLM-L6-v2", store_kind: str = "memory"):
    """Returns (item, hits, query) tuples by running retrieval per question."""
    from ingestion.chunking import ChunkableDocument, get_chunker
    from ingestion.embeddings import build_contextualizer, contextualize_text, make_embedder
    from ingestion.parsers import parse_file
    from retrieval.hybrid import HybridRetriever
    from store import get_store

    items = load_items()
    embedder = make_embedder(embedder_model)
    store = get_store(store_kind, dim=embedder.dimension())
    chunker = get_chunker("recursive")
    contextualizer = build_contextualizer()

    seen = {}
    for item in items:
        path = EVAL_DIR / item["doc"]
        if path not in seen:
            document, elements = parse_file(path)
            chunks = chunker.chunk(ChunkableDocument(document=document, elements=elements))
            seen[path] = document
            for chunk in chunks:
                text = (
                    contextualize_text(document, chunk, contextualizer)
                    if contextualizer
                    else chunk.text
                )
                store.upsert(chunk, embedder.embed_one(text))

    retriever = HybridRetriever(store, embedder.embed)
    return items, retriever


def build_ragas_dataset(items: list[dict], retriever) -> list:
    """Create RAGAS samples with retrieved contexts and generated answers."""
    from ragas.dataset_schema import SingleTurnSample

    from retrieval.generate import Answerer

    answerer = Answerer()
    samples = []
    for item in items:
        hits = retriever.search(item["question"], top_k=5)
        answer = answerer.answer(item["question"], hits)
        samples.append(
            SingleTurnSample(
                user_input=item["question"],
                reference=item["ground_truth"],
                response=answer.answer,
                retrieved_contexts=[h.text for h in hits],
            )
        )
    return samples


def build_metrics():
    """Instantiate RAGAS 0.4 metrics with a configured evaluator LLM."""
    from ragas.metrics.collections.answer_relevancy import AnswerRelevancy
    from ragas.metrics.collections.context_precision import ContextPrecision
    from ragas.metrics.collections.context_recall import ContextRecall
    from ragas.metrics.collections.faithfulness import Faithfulness

    llm = _evaluator_llm()
    embeddings = _evaluator_embeddings()
    return [
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=embeddings),
        ContextPrecision(llm=llm),
        ContextRecall(llm=llm),
    ]


def _evaluator_llm():
    """Build a Ragas evaluator LLM from env config (requires OPENAI_API_KEY)."""
    import os

    from openai import AsyncOpenAI

    from ragas.llms.base import llm_factory

    model = os.getenv("RAG_EVAL_MODEL", "gpt-4o-mini")
    client = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )
    return llm_factory(model, provider="openai", client=client)


def _evaluator_embeddings():
    """Build a Ragas evaluator embedding model from env config."""
    import os

    from openai import AsyncOpenAI

    from ragas.embeddings.base import embedding_factory

    model = os.getenv("RAG_EVAL_EMBEDDINGS_MODEL", "text-embedding-3-small")
    client = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )
    return embedding_factory("openai", model=model, client=client)


def evaluate(samples: list) -> list[dict]:
    """Score every sample with every metric (ragas 0.4 per-sample ascore API)."""
    return asyncio.run(_score_all(samples))


async def _score_all(samples: list) -> list[dict]:
    import inspect

    metrics = build_metrics()
    rows = []
    for sample in samples:
        row = {"question": sample.user_input}
        for metric in metrics:
            params = inspect.signature(metric.ascore).parameters
            kwargs = {}
            if "user_input" in params:
                kwargs["user_input"] = sample.user_input
            if "response" in params:
                kwargs["response"] = sample.response
            if "retrieved_contexts" in params:
                kwargs["retrieved_contexts"] = sample.retrieved_contexts
            if "reference" in params:
                kwargs["reference"] = sample.reference
            try:
                result = await metric.ascore(**kwargs)
                row[metric.name] = result.value
            except Exception as exc:
                row[metric.name] = None
                print(f"  [warn] {metric.name} failed: {exc}", file=sys.stderr)
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation")
    parser.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="Embedding model for retrieval",
    )
    parser.add_argument("--store", default="memory", choices=["memory", "pgvector", "qdrant"])
    args = parser.parse_args(argv)

    try:
        import ragas  # noqa: F401
    except ImportError:
        print(
            "ragas is not installed; run `pip install -r requirements.txt`",
            file=sys.stderr,
        )
        return 1

    items, retriever = run_pipeline(args.model, args.store)
    samples = build_ragas_dataset(items, retriever)
    try:
        rows = evaluate(samples)
    except Exception as exc:
        print(
            f"evaluation failed: {exc}\n"
            "Make sure RAG evaluation credentials are configured "
            "(OPENAI_API_KEY, optional RAG_EVAL_MODEL / RAG_EVAL_EMBEDDINGS_MODEL).",
            file=sys.stderr,
        )
        return 1
    import pandas as pd

    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())