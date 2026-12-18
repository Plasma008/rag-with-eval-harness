from __future__ import annotations

import anthropic

_SYSTEM = """\
You are a precise research assistant. Answer the user's question using ONLY the provided context.
Cite every claim with its source number in brackets, e.g. [1] or [2].
If the context does not contain enough information, say exactly:
"I don't have enough information in the provided context to answer this."
Never make up facts.\
"""


class Generator:
    def __init__(self, api_key: str, model: str = "claude-haiku-5-5") -> None:
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def generate(self, query: str, documents: list[dict]) -> dict:
        context_blocks = "\n\n".join(
            f"[{i + 1}] (source: {doc['source']})\n{doc['content']}"
            for i, doc in enumerate(documents)
        )
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": f"Context:\n{context_blocks}\n\nQuestion: {query}",
                }
            ],
        )
        answer = response.content[0].text
        cited_indices = {
            i for i, _ in enumerate(documents) if f"[{i + 1}]" in answer
        }
        return {
            "answer": answer,
            "sources": [documents[i]["source"] for i in sorted(cited_indices)],
            "documents": documents,
            "usage": {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
        }

    def rewrite_query(self, query: str) -> str:
        """Expand and clarify the query to improve retrieval recall."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=128,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Rewrite the following search query to be more specific and "
                        "retrieve better results from a document corpus. "
                        "Return ONLY the rewritten query, nothing else.\n\n"
                        f"Original query: {query}"
                    ),
                }
            ],
        )
        return response.content[0].text.strip()
