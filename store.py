"""Vector store abstraction: pgvector (default), Qdrant (alternative), in-memory.

pgvector keeps vector search inside the same Postgres instance as structured
metadata; Qdrant is the swappable choice for dedicated-vector-DB scenarios.
"""

from __future__ import annotations

import abc
import json
import math
import os
from typing import Any

from models import Chunk, RetrievalHit


class VectorStore(abc.ABC):
    @abc.abstractmethod
    def upsert(self, chunk: Chunk, vector: list[float]) -> None: ...

    @abc.abstractmethod
    def search(
        self, vector: list[float], top_k: int, filters: dict[str, Any] | None = None
    ) -> list[RetrievalHit]: ...

    @abc.abstractmethod
    def all_chunks(self) -> list[Chunk]: ...

    @abc.abstractmethod
    def count(self) -> int: ...

    @abc.abstractmethod
    def clear(self) -> None: ...

    @property
    def version(self) -> int:
        """Bumped on every mutation so caches (BM25 index) can invalidate."""
        return self._version

    def _bump(self) -> None:
        self._version += 1


class InMemoryStore(VectorStore):
    """Brute-force cosine store for tests and small demo corpora."""

    def __init__(self):
        self._items: list[tuple[Chunk, list[float]]] = []
        self._version = 0

    def upsert(self, chunk: Chunk, vector: list[float]) -> None:
        self._items = [(c, v) for c, v in self._items if c.id != chunk.id]
        self._items.append((chunk, vector))
        self._bump()

    def search(
        self, vector: list[float], top_k: int, filters: dict[str, Any] | None = None
    ) -> list[RetrievalHit]:
        scored: list[tuple[float, Chunk]] = []
        for chunk, vec in self._items:
            if filters and not _match_filters(chunk, filters):
                continue
            scored.append((_cosine(vec, vector), chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [_to_hit(chunk, score) for score, chunk in scored[:top_k]]

    def all_chunks(self) -> list[Chunk]:
        return [chunk for chunk, _ in self._items]

    def count(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()
        self._bump()


class PgVectorStore(VectorStore):
    """pgvector-backed store: one Postgres table, JSONB metadata, HNSW index."""

    def __init__(self, conninfo: str | None = None, dim: int = 384):
        self.conninfo = conninfo or os.getenv(
            "DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag"
        )
        self.dim = dim
        self._conn = None
        self._version = 0

    def _connect(self):
        if self._conn is None or self._conn.closed:
            import psycopg
            from pgvector.psycopg import register_vector

            self._conn = psycopg.connect(self.conninfo, autocommit=True)
            register_vector(self._conn)
            with self._conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chunks (
                        id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL,
                        text TEXT NOT NULL,
                        source_path TEXT NOT NULL DEFAULT '',
                        headings JSONB NOT NULL DEFAULT '[]'::jsonb,
                        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                        page INTEGER,
                        embedding vector(%s) NOT NULL
                    )
                    """,
                    (self.dim,),
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx "
                    "ON chunks USING hnsw (embedding vector_cosine_ops)"
                )
                cur.execute(
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS "
                    "source_path TEXT NOT NULL DEFAULT ''"
                )
        return self._conn

    def upsert(self, chunk: Chunk, vector: list[float]) -> None:
        conn = self._connect()
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO chunks
                    (id, document_id, text, source_path, headings, metadata, page, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    text = EXCLUDED.text,
                    source_path = EXCLUDED.source_path,
                    headings = EXCLUDED.headings,
                    metadata = EXCLUDED.metadata,
                    page = EXCLUDED.page,
                    embedding = EXCLUDED.embedding
                """,
                (
                    chunk.id,
                    chunk.document_id,
                    chunk.text,
                    chunk.source_path,
                    json.dumps(chunk.headings),
                    json.dumps(chunk.metadata),
                    chunk.page,
                    vector,
                ),
            )
        self._bump()

    def search(
        self, vector: list[float], top_k: int, filters: dict[str, Any] | None = None
    ) -> list[RetrievalHit]:
        conn = self._connect()
        where, params = "", []
        if filters:
            clauses = []
            for key, value in filters.items():
                clauses.append(f"metadata->>'{key}' = %s")
                params.append(str(value))
            where = "WHERE " + " AND ".join(clauses) + " "
        params += [vector, vector, top_k]
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id, document_id, text, source_path, headings, metadata, page,
                       1 - (embedding <=> %s::vector) AS score
                FROM chunks
                {where}
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                params,
            )
            hits = []
            for row in cur.fetchall():
                hits.append(
                    RetrievalHit(
                        chunk_id=row[0],
                        document_id=row[1],
                        text=row[2],
                        source_path=row[3],
                        score=float(row[7]),
                        headings=_from_json(row[4], []),
                        metadata=_from_json(row[5], {}),
                        page=row[6],
                    )
                )
            return hits

    def all_chunks(self) -> list[Chunk]:
        conn = self._connect()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, document_id, text, source_path, headings, metadata, page FROM chunks"
            )
            return [
                Chunk(
                    id=row[0],
                    document_id=row[1],
                    text=row[2],
                    source_path=row[3],
                    headings=_from_json(row[4], []),
                    metadata=_from_json(row[5], {}),
                    page=row[6],
                )
                for row in cur.fetchall()
            ]

    def count(self) -> int:
        conn = self._connect()
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks")
            return cur.fetchone()[0]

    def clear(self) -> None:
        conn = self._connect()
        with conn.cursor() as cur:
            cur.execute("TRUNCATE chunks")
        self._bump()


class QdrantStore(VectorStore):
    """Qdrant-backed store with payload-based filtering."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        collection: str = "chunks",
        dim: int = 384,
    ):
        self.url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
        self.api_key = api_key or os.getenv("QDRANT_API_KEY")
        self.collection = collection
        self.dim = dim
        self._client = None
        self._version = 0

    def _connect(self):
        if self._client is None:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            self._client = QdrantClient(
                url=self.url, api_key=self.api_key, timeout=30
            )
            vector_params = VectorParams(size=self.dim, distance=Distance.COSINE)
            if not self._client.collection_exists(self.collection):
                self._client.create_collection(
                    collection_name=self.collection, vectors_config=vector_params
                )
        return self._client

    def upsert(self, chunk: Chunk, vector: list[float]) -> None:
        from qdrant_client.models import PointStruct

        payload = {
            "document_id": chunk.document_id,
            "chunk_id": chunk.id,
            "text": chunk.text,
            "source_path": chunk.source_path,
            "headings": chunk.headings,
            "page": chunk.page,
            "metadata": chunk.metadata,
        }
        self._connect().upsert(
            collection_name=self.collection,
            points=[PointStruct(id=chunk.id, vector=vector, payload=payload)],
        )
        self._bump()

    def search(
        self, vector: list[float], top_k: int, filters: dict[str, Any] | None = None
    ) -> list[RetrievalHit]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        query_filter = None
        if filters:
            condition = [
                FieldCondition(key=f"metadata.{k}", match=MatchValue(value=v))
                for k, v in filters.items()
            ]
            query_filter = Filter(must=condition)
        result = self._connect().query_points(
            collection_name=self.collection,
            query=vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        )
        hits = []
        for point in result.points:
            payload = point.payload or {}
            hits.append(
                RetrievalHit(
                    chunk_id=payload.get("chunk_id", point.id),
                    document_id=payload.get("document_id", ""),
                    text=payload.get("text", ""),
                    source_path=payload.get("source_path", ""),
                    score=float(point.score),
                    headings=payload.get("headings", []),
                    page=payload.get("page"),
                    metadata=payload.get("metadata", {}),
                )
            )
        return hits

    def all_chunks(self) -> list[Chunk]:
        result = self._connect().scroll(
            collection_name=self.collection, limit=10000, with_payload=True
        )
        chunks = []
        for point in result[0]:
            payload = point.payload or {}
            chunks.append(
                Chunk(
                    id=payload.get("chunk_id", point.id),
                    document_id=payload.get("document_id", ""),
                    text=payload.get("text", ""),
                    source_path=payload.get("source_path", ""),
                    headings=payload.get("headings", []),
                    page=payload.get("page"),
                    metadata=payload.get("metadata", {}),
                )
            )
        return chunks

    def count(self) -> int:
        return self._connect().count(collection_name=self.collection).count

    def clear(self) -> None:
        self._connect().delete_collection(self.collection)
        self._bump()


def get_store(kind: str = "memory", dim: int = 384) -> VectorStore:
    """Build a store. Defaults to pgvector when Postgres is reachable, else memory."""
    if kind == "pgvector":
        return PgVectorStore(dim=dim)
    if kind == "qdrant":
        return QdrantStore(dim=dim)
    if kind == "memory":
        return InMemoryStore()
    raise ValueError(f"Unknown store kind: {kind}")


def _match_filters(chunk: Chunk, filters: dict[str, Any]) -> bool:
    return all(chunk.metadata.get(key) == value for key, value in filters.items())


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def _to_hit(chunk: Chunk, score: float) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        text=chunk.text,
        source_path=chunk.source_path,
        score=score,
        page=chunk.page,
        headings=chunk.headings,
        metadata=chunk.metadata,
    )


def _from_json(value, default):
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value or json.dumps(default))
    except (TypeError, ValueError):
        return default