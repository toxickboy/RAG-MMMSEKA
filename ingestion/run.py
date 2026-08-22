"""Ingestion CLI: parse -> chunk -> contextualize -> embed -> store."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ingestion.chunking import CHUNKER_REGISTRY, ChunkableDocument, get_chunker
from ingestion.embeddings import (
    build_contextualizer,
    contextualize_text,
    make_embedder,
)
from ingestion.parsers import parse_file
from store import VectorStore, get_store

SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".md", ".markdown", ".txt", ".jsonl"}


def collect_files(path: str | Path) -> list[Path]:
    p = Path(path)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(
            f
            for f in p.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    raise FileNotFoundError(f"No such path: {p}")


def ingest(
    path: str | Path,
    chunker_name: str = "recursive",
    model_name: str = "all-MiniLM-L6-v2",
    store_kind: str = "memory",
    use_contextual: bool = True,
    db_url: str | None = None,
    qdrant_url: str | None = None,
    chunker_kwargs: dict | None = None,
    store: VectorStore | None = None,
) -> dict:
    files = collect_files(path)
    if not files:
        raise ValueError(f"No supported files found under {path}")

    embedder = make_embedder(model_name)
    contextualizer = build_contextualizer() if use_contextual else None
    chunker = get_chunker(chunker_name, **(chunker_kwargs or {}))
    if store is None:
        store = get_store(store_kind, dim=embedder.dimension())

    if store_kind == "pgvector" and db_url:
        store.conninfo = db_url
    if store_kind == "qdrant" and qdrant_url:
        store.url = qdrant_url

    total_chunks = 0
    for file in files:
        document, elements = parse_file(file)
        chunks = chunker.chunk(ChunkableDocument(document=document, elements=elements))
        if not chunks:
            print(f"  [skip] {file.name}: no chunks produced")
            continue
        to_embed = [
            contextualize_text(document, chunk, contextualizer) if contextualizer else chunk.text
            for chunk in chunks
        ]
        vectors = embedder.embed(to_embed)
        for chunk, vector in zip(chunks, vectors):
            chunk.source_path = document.source_path
            store.upsert(chunk, vector)
        total_chunks += len(chunks)
        print(f"  [ok]   {file.name}: {len(chunks)} chunks ({document.source_type})")

    return {"documents": len(files), "chunks": total_chunks, "store_count": store.count()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest documents into the knowledge base")
    parser.add_argument("--path", required=True, help="File or directory to ingest")
    parser.add_argument(
        "--chunker",
        default="recursive",
        choices=sorted(CHUNKER_REGISTRY),
        help="Chunking strategy",
    )
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="Embedding model name")
    parser.add_argument(
        "--store",
        default="memory",
        choices=["memory", "pgvector", "qdrant"],
        help="Vector store backend (default pgvector when Postgres is up; use memory for demos)",
    )
    parser.add_argument("--db-url", default=None, help="Postgres connection string (pgvector)")
    parser.add_argument("--qdrant-url", default=None, help="Qdrant server URL")
    parser.add_argument(
        "--no-contextual",
        action="store_true",
        help="Skip contextual retrieval prefixes",
    )
    args = parser.parse_args(argv)

    try:
        summary = ingest(
            args.path,
            chunker_name=args.chunker,
            model_name=args.model,
            store_kind=args.store,
            use_contextual=not args.no_contextual,
            db_url=args.db_url,
            qdrant_url=args.qdrant_url,
        )
    except Exception as exc:  # pragma: no cover
        print(f"ingestion failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"done: {summary['documents']} documents, "
        f"{summary['chunks']} chunks in store ({summary['store_count']} rows)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
