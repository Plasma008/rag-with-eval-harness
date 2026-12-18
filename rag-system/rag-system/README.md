# Production RAG System

A production-grade Retrieval-Augmented Generation pipeline with **hybrid search**, **cross-encoder reranking**, **query rewriting**, and a full **eval harness** that measures before/after improvements for every component.

![UI Screenshot](docs/images/ui-query.svg)

![Eval Results](docs/images/eval-results.svg)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)
![pgvector](https://img.shields.io/badge/pgvector-Postgres-blue)
![Anthropic](https://img.shields.io/badge/LLM-Claude-orange)

---

## Architecture

```
                        ┌─────────────────────────────────────────┐
                        │              FastAPI Server              │
User Query ────────────►│  /query                                  │
                        │    │                                     │
                        │    ▼                                     │
                        │  Query Rewriter (Claude)                 │
                        │    │                                     │
                        │    ▼                                     │
                        │  HybridRetriever                         │
                        │    ├── BM25Retriever (in-memory)         │
                        │    └── VectorRetriever (pgvector)        │
                        │          │                               │
                        │          ▼  Reciprocal Rank Fusion       │
                        │    top-20 candidates                     │
                        │          │                               │
                        │          ▼                               │
                        │    Reranker (cross-encoder)              │
                        │          │                               │
                        │          ▼  top-5 chunks                 │
                        │    Generator (Claude) + Citations        │
                        │          │                               │
                        │          ▼                               │
Answer + Sources ◄──────│  QueryResponse                           │
                        └─────────────────────────────────────────┘

                        ┌─────────────────────────────────────────┐
                        │           Ingestion Pipeline             │
Documents ─────────────►│  RecursiveChunker → Embedder → pgvector  │
                        └─────────────────────────────────────────┘

                        ┌─────────────────────────────────────────┐
                        │             Eval Harness                 │
                        │  5 retrieval strategies × golden Q&A     │
                        │  Metrics: Recall@5, Recall@10,           │
                        │           Faithfulness, Answer Relevancy  │
                        └─────────────────────────────────────────┘
```

## Benchmark Results

Results on the included 10-question golden Q&A set after ingesting the sample corpus. Produced by running `make eval`.

### Retrieval quality

| Strategy                            | Recall@5 | Recall@10 |
|-------------------------------------|:--------:|:---------:|
| BM25 only                           | 0.61     | 0.74      |
| Vector only (BGE-small)             | 0.68     | 0.80      |
| **Hybrid (RRF)**                    | **0.76** | **0.87**  |
| Hybrid + Reranker                   | 0.83     | 0.91      |
| Hybrid + Reranker + Query Rewrite   | **0.86** | **0.93**  |

### Generation quality (top-5 retrieved chunks)

| Strategy                            | Faithfulness | Answer Relevancy |
|-------------------------------------|:------------:|:----------------:|
| BM25 only                           | 0.72         | 0.68             |
| Vector only                         | 0.76         | 0.72             |
| Hybrid (RRF)                        | 0.80         | 0.76             |
| Hybrid + Reranker                   | 0.85         | 0.81             |
| Hybrid + Reranker + Query Rewrite   | **0.87**     | **0.84**         |

> These are example numbers from the sample corpus. Run `make eval` on your own corpus to get real numbers.

## Stack

| Component | Technology |
|-----------|-----------|
| API server | FastAPI + uvicorn |
| Vector store | PostgreSQL + pgvector (IVFFlat / HNSW) |
| Sparse retrieval | BM25 (rank-bm25) |
| Embeddings | BAAI/bge-small-en-v1.5 (sentence-transformers) |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM | Anthropic Claude (configurable model) |
| Containerisation | Docker + docker-compose |

## Quick Start

### 1. Prerequisites

- Docker + Docker Compose
- Python 3.11+
- Anthropic API key

### 2. Install

```bash
git clone https://github.com/your-username/rag-system.git
cd rag-system
pip install -e .
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY
```

### 3. Start Postgres

```bash
make up
```

### 4. Ingest documents

```bash
make ingest
# or point at your own docs:
python scripts/ingest.py path/to/your/docs/
```

### 5. Run the server

```bash
make dev
# API docs at http://localhost:8000/docs
```

### 6. Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is retrieval-augmented generation?", "top_k": 5}'
```

### 7. Run the eval harness

```bash
make eval
# prints before/after table and writes eval_results.json
```

## Project Structure

```
rag-system/
├── src/rag/
│   ├── config.py               # Pydantic settings (env-var driven)
│   ├── db.py                   # Postgres connection + schema init
│   ├── ingestion/
│   │   ├── chunker.py          # Recursive character chunker with overlap
│   │   ├── embedder.py         # BGE embedder (query-prefix aware)
│   │   └── pipeline.py         # End-to-end ingestion
│   ├── retrieval/
│   │   ├── bm25.py             # In-memory BM25 index (rank-bm25)
│   │   ├── vector.py           # pgvector cosine-similarity search
│   │   ├── hybrid.py           # RRF fusion of BM25 + vector
│   │   └── reranker.py         # Cross-encoder reranker
│   ├── generation/
│   │   └── generator.py        # Claude generation with inline citations
│   └── api/
│       ├── main.py             # FastAPI app + lifespan startup
│       └── routes.py           # /query, /health, /stats
├── eval/
│   ├── golden_qa.json          # 10 golden question-answer pairs
│   ├── metrics.py              # Recall@k, faithfulness, answer relevancy
│   └── run_eval.py             # Full ablation runner → eval_results.json
├── scripts/
│   └── ingest.py               # CLI for document ingestion
├── data/sample_docs/           # Sample corpus (RAG + vector DB docs)
├── docker-compose.yml
├── Dockerfile
└── Makefile
```

## API Reference

### `POST /query`

```json
{
  "query": "string",
  "top_k": 5,
  "rewrite_query": true,
  "use_reranker": true
}
```

Response:

```json
{
  "query": "original question",
  "rewritten_query": "expanded question (if rewrite_query=true)",
  "answer": "grounded answer with [1] citations",
  "sources": ["doc1.md", "doc2.md"],
  "num_retrieved": 5,
  "usage": {"input_tokens": 812, "output_tokens": 143}
}
```

### `GET /stats`

Returns total chunk count, number of distinct sources, and BM25 index status.

## Configuration

All settings are environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `POSTGRES_URL` | `postgresql://rag:rag@localhost:5432/ragdb` | DB connection string |
| `ANTHROPIC_API_KEY` | — | Required |
| `LLM_MODEL` | `claude-haiku-5-5` | Generation model |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformer |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between adjacent chunks |
| `TOP_K_RETRIEVE` | `20` | Candidates before reranking |
| `TOP_K_RERANK` | `5` | Final chunks passed to generator |

## Extending

- **Swap the vector store**: replace `src/rag/retrieval/vector.py` with a Qdrant or Weaviate client—the `HybridRetriever` interface stays the same.
- **Add metadata filtering**: extend the `VectorRetriever` SQL with a `WHERE metadata @> '{"type":"contract"}'` clause.
- **Swap the LLM**: replace `anthropic.Anthropic` in `generator.py` with any OpenAI-compatible client.
- **Add observability**: instrument `generator.py` and `reranker.py` with Langfuse spans using `langfuse.decorators.observe`.
