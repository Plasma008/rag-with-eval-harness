# Retrieval-Augmented Generation (RAG)

## Overview

Retrieval-Augmented Generation (RAG) is an architecture that combines a retrieval system with a
generative language model. Rather than relying solely on the parametric knowledge baked into the
model's weights, RAG fetches relevant passages from an external corpus at inference time and
conditions the generation on those passages. This grounding dramatically reduces hallucination and
lets the system answer questions about content that postdates the model's training cutoff.

The canonical RAG pipeline has three stages: (1) indexing, where documents are chunked and
embedded into a vector store; (2) retrieval, where the user query is used to fetch the most
relevant chunks; and (3) generation, where a language model produces an answer conditioned on the
retrieved context.

## Chunking Strategies

Chunking is the process of splitting documents into smaller pieces before embedding. The choice of
chunk size and overlap significantly affects retrieval quality.

A chunk that is too large dilutes the signal—the embedding averages over many topics and may not
strongly represent any single fact. A chunk that is too small may omit necessary surrounding
context, causing the model to produce incomplete answers.

Recursive character chunking splits on progressively smaller separators (double newline, single
newline, sentence boundary, word boundary) until each piece fits within the target size. An overlap
of 10–15% of the chunk size is commonly added so that facts near a boundary are captured in
adjacent chunks.

Fixed-size chunking simply splits every N tokens regardless of content boundaries. It is fast and
predictable but can truncate mid-sentence.

Semantic chunking uses embedding similarity to detect topic shifts and places boundaries where the
semantic similarity between consecutive sentences drops sharply.

## Dense vs. Sparse Retrieval

**Sparse retrieval** uses a bag-of-words representation. BM25 (Best Match 25) is the most popular
algorithm. It scores each document based on the term frequency of query words relative to their
inverse document frequency across the corpus. BM25 is fast, interpretable, and excels at exact
keyword matches and rare-term lookup. Its weakness is vocabulary mismatch: a document that uses
"myocardial infarction" will not match a query for "heart attack" unless query expansion is applied.

**Dense retrieval** embeds both queries and documents with a neural encoder (e.g.,
sentence-transformers) and measures cosine or dot-product similarity in the resulting vector space.
Because the encoder maps semantically equivalent phrases to nearby vectors, dense retrieval handles
paraphrase and synonym matching naturally. It requires a vector index such as pgvector, Qdrant, or
FAISS for efficient approximate nearest-neighbour (ANN) search.

## Hybrid Search and Reciprocal Rank Fusion

Combining sparse and dense retrieval captures the strengths of both. BM25 handles precise keyword
matching while vector search handles semantic similarity. The two ranked lists are merged with
Reciprocal Rank Fusion (RRF):

```
score(d) = Σ  1 / (k + rank_i(d))
            i
```

where k is a constant (typically 60) that reduces the impact of high-rank documents. RRF is
parameter-free, robust to score scale differences, and consistently outperforms weighted linear
combination in information-retrieval benchmarks.

## Cross-Encoder Reranking

A bi-encoder model (used for initial retrieval) embeds query and document independently and
compares the resulting vectors. This is fast but loses query-document interaction.

A cross-encoder takes the query and document concatenated as a single input and produces a scalar
relevance score. Because it attends to both simultaneously, it captures fine-grained matching
signals at the cost of being too slow to run over the full corpus. The standard pattern is to use a
bi-encoder to retrieve the top-20–50 candidates, then rerank with a cross-encoder to identify the
best 5.

Popular cross-encoder models include `cross-encoder/ms-marco-MiniLM-L-6-v2` (fast, 22M params)
and `cross-encoder/ms-marco-electra-base` (slower, higher accuracy).

## Query Rewriting

Vocabulary mismatch between user queries and document language is a common failure mode. Query
rewriting uses an LLM to expand, clarify, or reformulate the original query before retrieval. For
example, the query "how do I make my RAG faster?" might be rewritten to "techniques to reduce
latency in a retrieval-augmented generation pipeline including approximate nearest neighbour search
optimisation and caching strategies."

This one step typically raises Recall@10 by 3–7 percentage points on domain-specific corpora.

## Evaluation Metrics

**Retrieval Recall@k** measures whether at least one golden document appears in the top-k
retrieved results. It is the primary signal for retrieval quality.

**Answer faithfulness** measures whether every factual claim in the generated answer is supported
by the retrieved context. It is typically measured with an LLM-as-judge prompt that returns a score
in [0, 1]. A fully faithful answer only uses information present in the context; a faithfulness
score of 1.0 means no hallucination.

**Answer relevancy** measures how well the answer addresses the question. It can be approximated
by the cosine similarity between the question embedding and the answer embedding, or measured with
an LLM judge.

Together these three metrics characterise the system end-to-end: recall@k tells you whether the
right information was retrieved; faithfulness tells you whether the LLM stayed on-document;
relevancy tells you whether the answer actually addressed the question.
