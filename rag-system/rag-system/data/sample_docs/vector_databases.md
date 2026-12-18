# Vector Databases

## What Is a Vector Database?

A vector database stores high-dimensional numerical vectors alongside metadata and provides
efficient similarity search over them. Unlike a traditional relational database that retrieves rows
by exact key or range predicate, a vector database answers queries of the form "find the N vectors
most similar to this query vector"—a task known as k-nearest-neighbour (kNN) or approximate
nearest-neighbour (ANN) search.

Vector databases are the storage backbone of modern semantic search, recommendation systems, and
RAG pipelines. The same infrastructure that finds the most similar product image to a photo also
retrieves the most relevant document chunks for a language-model context window.

## Approximate Nearest-Neighbour Search

Exact kNN search requires comparing the query vector against every stored vector, which is
O(n · d) per query. For millions of 384-dimensional vectors this is too slow for interactive use.
ANN indexes trade a small amount of recall for much faster query times, typically achieving
95–99% recall at 10–100x the speed of exact search.

The two most popular ANN algorithms in production are **IVFFlat** and **HNSW**.

### IVFFlat

IVFFlat (Inverted File with Flat Quantization) clusters the dataset into a fixed number of
Voronoi cells during an offline training phase. At query time it identifies the nearest cluster
centroids (the number of probes is a tunable parameter) and exhaustively searches only those
cells. It is memory-efficient and cheap to build, but requires a training step and achieves lower
recall than HNSW at comparable query budgets.

### HNSW

HNSW (Hierarchical Navigable Small World) builds a multi-layer proximity graph. The top layers
are sparse and allow long-range traversal; lower layers are dense and handle local fine-grained
search. At query time the algorithm greedy-traverses the graph starting from the highest layer.
HNSW delivers higher recall, faster queries, and no training step, but uses substantially more
memory (typically 2–8× IVFFlat for the same dataset).

## pgvector

pgvector is a PostgreSQL extension that adds a `VECTOR(n)` data type and two ANN index types:
IVFFlat and HNSW. It is the simplest path to adding vector search to an existing Postgres stack
because no additional infrastructure is required—vectors live in ordinary tables alongside
relational data, enabling JOIN-based filtering, ACID transactions, and standard Postgres backups.

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id        SERIAL PRIMARY KEY,
    content   TEXT,
    source    TEXT,
    embedding VECTOR(384)
);

-- IVFFlat index (requires a training step once ~1 k rows are inserted)
CREATE INDEX ON documents
    USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- HNSW index (no training required, better recall)
CREATE INDEX ON documents
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
```

The `<=>` operator computes cosine distance; `<#>` computes negative inner product; `<->` computes
L2 distance.

## Qdrant

Qdrant is a dedicated vector database written in Rust. It supports HNSW natively, provides payload
filtering (ANN + WHERE predicate pushed into the index), and exposes a gRPC and REST API. It is
well-suited to large-scale deployments that outgrow Postgres or require fine-grained control over
index parameters. Qdrant also supports quantization (scalar and product) to reduce memory at a
small recall cost.

## FAISS

FAISS (Facebook AI Similarity Search) is a CPU/GPU library rather than a managed database. It
implements dozens of ANN algorithms and quantization schemes and is the reference implementation
most research papers benchmark against. FAISS is not persistent by default—indexes must be
serialized to disk manually—making it most suitable for batch offline use or as the backing index
inside higher-level systems like LlamaIndex.

## Choosing an Index

| Factor               | IVFFlat         | HNSW             |
|----------------------|-----------------|------------------|
| Build time           | Fast            | Moderate         |
| Memory usage         | Low             | High             |
| Query recall @ fixed | Lower           | Higher           |
| Training required    | Yes (>1 k rows) | No               |
| Filtering support    | Limited         | Excellent (Qdrant)|

For most RAG use cases with fewer than 10 million chunks, pgvector with HNSW provides the best
trade-off: high recall, no operational overhead beyond Postgres, and easy integration with
existing tooling.
