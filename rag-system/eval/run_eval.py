#!/usr/bin/env python3
"""
Evaluate retrieval and generation quality across multiple strategies.

Usage:
    python eval/run_eval.py [--golden eval/golden_qa.json] [--out eval_results.json]

Outputs a table like:

  Strategy                              R@5    R@10   Faith  RelAns
  ----------------------------------------------------------------
  BM25 only                            0.61   0.74   0.72   0.68
  Vector only                          0.68   0.80   0.76   0.72
  Hybrid (RRF)                         0.76   0.87   0.80   0.76
  Hybrid + Reranker                    0.83   0.91   0.85   0.81
  Hybrid + Reranker + Query Rewrite    0.86   0.93   0.87   0.84
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anthropic
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from sentence_transformers import SentenceTransformer

from src.rag.config import Settings
from src.rag.db import get_conn, init_db
from src.rag.generation.generator import Generator
from src.rag.ingestion.embedder import Embedder
from src.rag.retrieval.bm25 import BM25Retriever
from src.rag.retrieval.hybrid import HybridRetriever
from src.rag.retrieval.reranker import Reranker
from src.rag.retrieval.vector import VectorRetriever
from eval.metrics import answer_relevancy, faithfulness_score, recall_at_k


def main(golden_path: str = "eval/golden_qa.json", out_path: str = "eval_results.json") -> None:
    settings = Settings()
    conn = get_conn(settings.postgres_url)
    init_db(conn)

    embedder = Embedder(settings.embedding_model)
    sem_model = SentenceTransformer(settings.embedding_model)
    judge = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    with conn.cursor() as cur:
        cur.execute("SELECT id, content, source FROM documents")
        all_docs = [{"id": r[0], "content": r[1], "source": r[2]} for r in cur.fetchall()]

    bm25 = BM25Retriever()
    bm25.build(all_docs)
    vector_ret = VectorRetriever(conn, embedder)
    hybrid_ret = HybridRetriever(bm25, vector_ret)
    reranker = Reranker(settings.reranker_model)
    generator = Generator(settings.anthropic_api_key, settings.llm_model)

    with open(golden_path) as f:
        golden = json.load(f)

    def _strategy_bm25(q):
        return bm25.retrieve(q, 20)

    def _strategy_vector(q):
        return vector_ret.retrieve(q, 20)

    def _strategy_hybrid(q):
        return hybrid_ret.retrieve(q, 20)

    def _strategy_hybrid_rerank(q):
        return reranker.rerank(q, hybrid_ret.retrieve(q, 20), 5)

    def _strategy_full(q):
        rq = generator.rewrite_query(q)
        return reranker.rerank(rq, hybrid_ret.retrieve(rq, 20), 5)

    strategies = [
        ("BM25 only",                         _strategy_bm25),
        ("Vector only",                        _strategy_vector),
        ("Hybrid (RRF)",                       _strategy_hybrid),
        ("Hybrid + Reranker",                  _strategy_hybrid_rerank),
        ("Hybrid + Reranker + Query Rewrite",  _strategy_full),
    ]

    header = f"\n{'Strategy':<42} {'R@5':>5} {'R@10':>5} {'Faith':>6} {'RelAns':>7}"
    print(header)
    print("-" * len(header))

    all_results = []
    for name, retriever_fn in strategies:
        r5_scores, r10_scores, faith_scores, rel_scores = [], [], [], []

        for item in golden:
            q = item["question"]
            golden_sources = item["golden_sources"]

            docs = retriever_fn(q)
            retrieved_sources = [d["source"] for d in docs]

            r5_scores.append(recall_at_k(retrieved_sources, golden_sources, 5))
            r10_scores.append(recall_at_k(retrieved_sources, golden_sources, 10))

            top5 = docs[:5]
            answer = generator.generate(q, top5)["answer"]
            faith_scores.append(faithfulness_score(answer, [d["content"] for d in top5], judge))
            rel_scores.append(answer_relevancy(q, answer, sem_model))

        row = {
            "strategy": name,
            "recall_at_5": float(np.mean(r5_scores)),
            "recall_at_10": float(np.mean(r10_scores)),
            "faithfulness": float(np.mean(faith_scores)),
            "answer_relevancy": float(np.mean(rel_scores)),
        }
        all_results.append(row)
        print(
            f"{name:<42} {row['recall_at_5']:>5.3f} {row['recall_at_10']:>5.3f} "
            f"{row['faithfulness']:>6.3f} {row['answer_relevancy']:>7.3f}"
        )

    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")
    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default="eval/golden_qa.json")
    parser.add_argument("--out", default="eval_results.json")
    args = parser.parse_args()
    main(args.golden, args.out)
