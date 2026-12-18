from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

router = APIRouter()


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(5, ge=1, le=20)
    rewrite_query: bool = True
    use_reranker: bool = True


class QueryResponse(BaseModel):
    query: str
    rewritten_query: str | None
    answer: str
    sources: list[str]
    num_retrieved: int
    usage: dict


class IngestRequest(BaseModel):
    file_path: str


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, request: Request) -> QueryResponse:
    state = request.app.state
    settings = state.settings

    q = req.query
    rewritten: str | None = None

    if req.rewrite_query:
        rewritten = state.generator.rewrite_query(q)
        q = rewritten

    docs = state.hybrid.retrieve(q, top_k=settings.top_k_retrieve)

    if req.use_reranker:
        docs = state.reranker.rerank(q, docs, top_k=req.top_k)
    else:
        docs = docs[: req.top_k]

    result = state.generator.generate(req.query, docs)

    return QueryResponse(
        query=req.query,
        rewritten_query=rewritten,
        answer=result["answer"],
        sources=result["sources"],
        num_retrieved=len(docs),
        usage=result["usage"],
    )


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/stats")
def stats(request: Request) -> dict:
    state = request.app.state
    with state.conn.cursor() as cur:
        cur.execute("SELECT COUNT(*), COUNT(DISTINCT source) FROM documents")
        total_chunks, total_sources = cur.fetchone()
    return {
        "total_chunks": total_chunks,
        "total_sources": total_sources,
        "bm25_indexed": state.bm25._index is not None,
    }
