from __future__ import annotations

import re

from rank_bm25 import BM25Okapi


class BM25Retriever:
    """In-memory BM25 index built from the document store at startup."""

    def __init__(self) -> None:
        self._index: BM25Okapi | None = None
        self._docs: list[dict] = []

    def build(self, documents: list[dict]) -> None:
        self._docs = documents
        tokenized = [_tokenize(d["content"]) for d in documents]
        self._index = BM25Okapi(tokenized)

    def retrieve(self, query: str, top_k: int = 20) -> list[dict]:
        if self._index is None or not self._docs:
            return []
        scores = self._index.get_scores(_tokenize(query))
        ranked = sorted(zip(self._docs, scores), key=lambda x: x[1], reverse=True)
        return [{"bm25_score": float(s), **doc} for doc, s in ranked[:top_k]]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())
