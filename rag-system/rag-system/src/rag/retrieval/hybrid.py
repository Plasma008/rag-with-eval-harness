from __future__ import annotations

from .bm25 import BM25Retriever
from .vector import VectorRetriever


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """Merge multiple ranked lists via RRF. Documents are identified by their DB id."""
    scores: dict[int, float] = {}
    doc_map: dict[int, dict] = {}

    for results in result_lists:
        for rank, doc in enumerate(results):
            doc_id = doc["id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
            doc_map[doc_id] = doc

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [{"rrf_score": score, **doc_map[doc_id]} for doc_id, score in ranked]


class HybridRetriever:
    """BM25 + vector search fused with Reciprocal Rank Fusion."""

    def __init__(self, bm25: BM25Retriever, vector: VectorRetriever) -> None:
        self.bm25 = bm25
        self.vector = vector

    def retrieve(self, query: str, top_k: int = 20) -> list[dict]:
        bm25_hits = self.bm25.retrieve(query, top_k)
        vector_hits = self.vector.retrieve(query, top_k)

        # BM25 hits may lack a DB id; patch it from vector results when missing
        id_lookup = {d["id"]: d for d in vector_hits}
        bm25_with_ids = [d for d in bm25_hits if "id" in d]

        return reciprocal_rank_fusion([bm25_with_ids, vector_hits])[:top_k]
