# Production RAG System

Retrieval-Augmented Generation pipeline with **hybrid search** (BM25 + pgvector), **cross-encoder reranking**, **LLM query rewriting**, **cited answers**, and an **eval harness** that measures what each component actually adds.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![pgvector](https://img.shields.io/badge/Postgres-pgvector-blue)
![LLM](https://img.shields.io/badge/LLM-Claude-orange)

## Preview

> UI and terminal output below are design mockups showing the intended layout; see [Results](#results) for how to produce real numbers.

![Query UI](docs/images/ui-query.svg)

![Eval output](docs/images/eval-results.svg)

## Features

- **Hybrid retrieval**: BM25 (keyword) and pgvector (semantic) results merged with Reciprocal Rank Fusion
- **Cross-encoder reranking**: top-20 candidates rescored down to the best 5
- **Query rewriting**: an LLM expands the query before retrieval to close vocabulary gaps
- **Grounded answers with citations**: every claim cites a numbered source chunk
- **Eval harness**: compares 5 retrieval strategies on a golden Q&A set (Recall@5, Recall@10, faithfulness, answer relevancy)
- **FastAPI service** with `/query`, `/health`, `/stats`, plus a lightweight web frontend
- **Dockerised Postgres + pgvector**

## Architecture

```
Query -> Query rewrite (LLM) -> Hybrid retrieval -> Cross-encoder rerank -> Generator (LLM) -> Answer + citations
                                  |- BM25 (in-memory)
                                  |- pgvector (cosine)
                                  '- fused with RRF (top-20)

Ingestion: Documents -> Recursive chunker (size/overlap) -> BGE embeddings -> Postgres/pgvector
```

## Stack

| Layer | Technology |
|---|---|
| API | FastAPI, uvicorn |
| Vector store | PostgreSQL + pgvector |
| Sparse search | rank-bm25 |
| Embeddings | BAAI/bge-small-en-v1.5 (sentence-transformers) |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM | Anthropic Claude (model set via env var) |
| Infra | Docker Compose |

## Quick start

Requires Python 3.11+, Docker, and an Anthropic API key.

```powershell
# 1. Install
pip install -e .
Copy-Item .env.example .env        # then set ANTHROPIC_API_KEY in .env

# 2. Start Postgres + pgvector
docker compose up -d db

# 3. Ingest the sample documents
python scripts/ingest.py data/sample_docs/

# 4. Run the API (docs at http://localhost:8000/docs)
python -m uvicorn src.rag.api.main:app --port 8000

# 5. Open frontend/index.html in a browser to use the UI
```

Query via curl:

```bash
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"query": "What is retrieval-augmented generation?", "top_k": 5}'
```

On macOS/Linux, `make up`, `make ingest`, `make dev`, and `make eval` wrap the same commands.

## Results

Run the ablation to benchmark each component on your corpus:

```powershell
python eval/run_eval.py
```

It evaluates these strategies on `eval/golden_qa.json` and writes `eval_results.json`:

| Strategy | Recall@5 | Recall@10 | Faithfulness | Answer relevancy |
|---|---|---|---|---|
| BM25 only | TBD | TBD | TBD | TBD |
| Vector only | TBD | TBD | TBD | TBD |
| Hybrid (RRF) | TBD | TBD | TBD | TBD |
| Hybrid + reranker | TBD | TBD | TBD | TBD |
| Hybrid + reranker + query rewrite | TBD | TBD | TBD | TBD |

*Replace TBD with your measured numbers after running the eval.*

**Metrics**
- **Recall@k**: fraction of golden source documents found in the top-k results
- **Faithfulness**: LLM-as-judge score for whether every claim is supported by the retrieved context
- **Answer relevancy**: cosine similarity between question and answer embeddings

## API

`POST /query`

```json
{ "query": "string", "top_k": 5, "rewrite_query": true, "use_reranker": true }
```

Returns `answer` (with `[n]` citations), `sources`, `rewritten_query`, `num_retrieved`, and token `usage`. `GET /stats` reports chunk count, source count, and BM25 index status.

## Project structure

```
src/rag/
  config.py        settings via environment variables
  db.py            Postgres connection and schema
  ingestion/       chunker, embedder, pipeline
  retrieval/       bm25, vector, hybrid (RRF), reranker
  generation/      LLM generator with citations
  api/             FastAPI app and routes
eval/              golden Q&A set, metrics, ablation runner
scripts/ingest.py  document ingestion CLI
frontend/          single-file web UI
docs/images/       README images
```

## Configuration

Set in `.env` (see `.env.example`): `POSTGRES_URL`, `ANTHROPIC_API_KEY`, `LLM_MODEL`, `EMBEDDING_MODEL`, `RERANKER_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K_RETRIEVE`, `TOP_K_RERANK`.

## Roadmap

- Langfuse tracing for retrieval and generation spans
- HNSW index and metadata filtering
- Larger golden set and Ragas/DeepEval comparison
- Chunking-strategy ablation (fixed vs recursive vs semantic)

## License

MIT
