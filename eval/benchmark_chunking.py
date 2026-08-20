"""Chunking benchmark: four strategies head-to-head on offline retrieval metrics.

Runs the full pipeline (parse -> chunk -> embed -> hybrid retrieve) for each
chunker over the eval dataset and reports hit@k, MRR, and recall@k per strategy,
so chunking changes can be compared objectively without an LLM.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ingestion.chunking import CHUNKER_REGISTRY, ChunkableDocument, get_chunker
from ingestion.embeddings import build_contextualizer, contextualize_text, make_embedder
from ingestion.parsers import parse_file
from retrieval.hybrid import HybridRetriever
from store import InMemoryStore

EVAL_DIR = Path(__file__).parent / "eval_dataset"
DEFAULT_CHUNKERS = ["fixed", "recursive", "semantic", "hierarchical"]


def load_items() -> list[dict]:
    items = []
    for line in (EVAL_DIR / "items.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def build_store(items: list[dict], chunker_name: str, embedder) -> InMemoryStore:
    chunker = get_chunker(chunker_name)
    contextualizer = build_contextualizer()
    store = InMemoryStore()
    for item in items:
        path = EVAL_DIR / item["doc"]
        document, elements = parse_file(path)
        chunks = chunker.chunk(ChunkableDocument(document=document, elements=elements))
        texts = [
            contextualize_text(document, chunk, contextualizer) if contextualizer else chunk.text
            for chunk in chunks
        ]
        for chunk, text in zip(chunks, texts):
            store.upsert(chunk, embedder.embed_one(text))
    return store


def evaluate(store: InMemoryStore, embedder, items: list[dict], top_k: int = 5) -> dict:
    retriever = HybridRetriever(store, embedder.embed)
    hits_at_k = 0
    mrr_sum = 0.0
    recalls = []
    for item in items:
        keys = [k.lower() for k in item["answer_keys"]]
        hits = retriever.search(item["question"], top_k=top_k)
        texts = [h.text.lower() for h in hits]
        found_ranks = [
            i + 1 for i, t in enumerate(texts) if any(k in t for k in keys)
        ]
        found = sorted(set(found_ranks))
        if found:
            hits_at_k += 1
            mrr_sum += 1.0 / found[0]
        found_keys = sum(1 for k in keys if any(k in t for t in texts))
        recalls.append(found_keys / len(keys))
    n = len(items)
    return {
        "hit@{top_k}": hits_at_k / n,
        "mrr": mrr_sum / n,
        "recall@{top_k}": sum(recalls) / n,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chunking strategy benchmark")
    parser.add_argument(
        "--chunkers",
        nargs="+",
        default=DEFAULT_CHUNKERS,
        choices=sorted(CHUNKER_REGISTRY),
        help="Chunkers to compare",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    args = parser.parse_args(argv)

    items = load_items()
    if not items:
        print("no eval items found", file=sys.stderr)
        return 1
    embedder = make_embedder(args.model)

    rows = []
    for name in args.chunkers:
        store = build_store(items, name, embedder)
        metrics = evaluate(store, embedder, items, top_k=args.top_k)
        rows.append((name, metrics))
        print(f"{name:12s} " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

    print("\nSummary (higher is better; mean over questions):")
    header = f"{'chunker':12s} " + " ".join(
        f"{k:>10s}" for k in rows[0][1]
    )
    print(header)
    for name, metrics in rows:
        print(f"{name:12s} " + " ".join(f"{v:10.3f}" for v in metrics.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())