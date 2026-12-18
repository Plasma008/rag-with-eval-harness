from __future__ import annotations

from sentence_transformers import CrossEncoder


class Reranker:
    """Cross-encoder reranker; refines a candidate set to the best top_k."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, documents: list[dict], top_k: int = 5) -> list[dict]:
        if not documents:
            return []
        pairs = [(query, doc["content"]) for doc in documents]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        return [{"rerank_score": float(score), **doc} for doc, score in ranked[:top_k]]
