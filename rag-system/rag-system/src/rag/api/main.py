from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from ..config import Settings
from ..db import get_conn, init_db
from ..generation.generator import Generator
from ..ingestion.embedder import Embedder
from ..retrieval.bm25 import BM25Retriever
from ..retrieval.hybrid import HybridRetriever
from ..retrieval.reranker import Reranker
from ..retrieval.vector import VectorRetriever
from .routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    conn = get_conn(settings.postgres_url)
    init_db(conn)

    embedder = Embedder(settings.embedding_model)
    bm25 = BM25Retriever()
    vector_ret = VectorRetriever(conn, embedder)
    hybrid_ret = HybridRetriever(bm25, vector_ret)
    reranker = Reranker(settings.reranker_model)
    generator = Generator(settings.anthropic_api_key, settings.llm_model)

    with conn.cursor() as cur:
        cur.execute("SELECT id, content, source FROM documents")
        docs = [{"id": r[0], "content": r[1], "source": r[2]} for r in cur.fetchall()]
    if docs:
        bm25.build(docs)

    app.state.conn = conn
    app.state.settings = settings
    app.state.embedder = embedder
    app.state.bm25 = bm25
    app.state.hybrid = hybrid_ret
    app.state.reranker = reranker
    app.state.generator = generator

    yield

    conn.close()


app = FastAPI(
    title="RAG System",
    description="Production RAG with hybrid search, cross-encoder reranking, and query rewriting",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)
