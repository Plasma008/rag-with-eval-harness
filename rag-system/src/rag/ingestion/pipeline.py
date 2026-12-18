from __future__ import annotations

from pathlib import Path

import psycopg2

from ..config import Settings
from .chunker import RecursiveChunker
from .embedder import Embedder


class IngestionPipeline:
    def __init__(self, conn: psycopg2.extensions.connection, settings: Settings) -> None:
        self.conn = conn
        self.chunker = RecursiveChunker(settings.chunk_size, settings.chunk_overlap)
        self.embedder = Embedder(settings.embedding_model)

    def ingest_file(self, path: str) -> int:
        text = Path(path).read_text(encoding="utf-8")
        source = Path(path).name
        chunks = self.chunker.chunk(text, source=source)
        if not chunks:
            return 0

        texts = [c["content"] for c in chunks]
        embeddings = self.embedder.embed(texts)

        with self.conn.cursor() as cur:
            for chunk, emb in zip(chunks, embeddings):
                cur.execute(
                    """
                    INSERT INTO documents (content, source, chunk_index, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    """,
                    (chunk["content"], chunk["source"], chunk["chunk_index"], emb.tolist()),
                )
        self.conn.commit()
        return len(chunks)

    def clear(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute("TRUNCATE documents RESTART IDENTITY")
        self.conn.commit()
