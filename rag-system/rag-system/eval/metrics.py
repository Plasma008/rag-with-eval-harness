from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


def recall_at_k(retrieved_sources: list[str], golden_sources: list[str], k: int) -> float:
    """Fraction of golden sources that appear in the top-k retrieved sources."""
    if not golden_sources:
        return 0.0
    top_k_set = set(retrieved_sources[:k])
    golden_set = set(golden_sources)
    return len(top_k_set & golden_set) / len(golden_set)


def answer_relevancy(question: str, answer: str, model: SentenceTransformer) -> float:
    """Cosine similarity between question and answer embeddings."""
    q_emb = model.encode(question, normalize_embeddings=True)
    a_emb = model.encode(answer, normalize_embeddings=True)
    return float(np.dot(q_emb, a_emb))


def faithfulness_score(answer: str, contexts: list[str], judge_client) -> float:
    """
    LLM-as-judge: fraction of answer claims grounded in the retrieved context.
    Returns a float in [0, 1].
    """
    context_str = "\n".join(f"- {c[:400]}" for c in contexts[:5])
    prompt = (
        "You are an evaluator. Given a context and an answer, rate how faithful the answer "
        "is to the context on a scale from 0.0 to 1.0.\n"
        "Faithfulness = every factual claim in the answer is supported by the context.\n"
        "Return ONLY a decimal number between 0 and 1. No explanation.\n\n"
        f"Context:\n{context_str}\n\n"
        f"Answer: {answer}"
    )
    response = judge_client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=16,
        messages=[{"role": "user", "content": prompt}],
    )
    try:
        return float(response.content[0].text.strip())
    except (ValueError, IndexError):
        return 0.5
