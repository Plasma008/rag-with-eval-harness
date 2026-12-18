from __future__ import annotations

import psycopg2

from ..ingestion.embedder import Embedder


class VectorRetriever:
    """pgvector cosine-similarity search."""

    def __init__(self, conn: psycopg2.extensions.connection, embedder: Embedder) -> None:
        self.conn = conn
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = 20) -> list[dict]:
        qvec = self.embedder.embed_query(query).tolist()
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, content, source, chunk_index,
                       1 - (embedding <=> %s::vector) AS score
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (qvec, qvec, top_k),
            )
            rows = cur.fetchall()
        return [
            {"id": r[0], "content": r[1], "source": r[2], "chunk_index": r[3], "vector_score": float(r[4])}
            for r in rows
        ]
