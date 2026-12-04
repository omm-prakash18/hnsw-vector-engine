# hnsw-vector-engine

A vector search engine written from scratch in Rust. It has its own HNSW index, a write-ahead log for durability, hybrid search (BM25 keywords plus vectors), metadata filtering, and a small HTTP API.

No Pinecone, no FAISS inside the engine. FAISS and pgvector are used only as baselines in the benchmarks.

> Status: **architecture phase.** This repo holds the design. Code comes next, following the roadmap below.

## Why

Vector databases are central to every RAG system, but most projects only call one. This project builds the core parts:

| Part | What it does |
|---|---|
| HNSW graph index | Approximate nearest neighbour search in roughly O(log n) |
| Write-ahead log + snapshots | Data survives crashes and restarts |
| BM25 inverted index | Keyword search |
| Hybrid fusion (RRF / weighted) | Merges keyword and vector results |
| Metadata filtering | `where: {"lang": "en", "year": {"$gte": 2020}}` during the graph walk |
| HTTP API (axum) | Collections, upsert, delete, search, stats |

## Documents

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): components, data flow, every module and its main functions, middleware stack, storage format, concurrency
- [docs/API.md](docs/API.md): HTTP endpoints with request and response examples
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): how recall and speed are measured against FAISS and pgvector

## Planned layout

```
hnsw-vector-engine/
├── Cargo.toml                 # workspace
├── crates/
│   ├── vecore/                # distance functions, vector types (SIMD)
│   ├── hnsw/                  # HNSW graph index
│   ├── textindex/             # tokenizer + BM25 inverted index
│   ├── filter/                # metadata store + filter expressions
│   ├── storage/               # WAL, snapshots, recovery
│   ├── engine/                # collections, hybrid search, query planner
│   └── server/                # axum HTTP API + middleware
├── bench/                     # benchmark runner, FAISS/pgvector baselines (Python)
└── docs/
```

## Roadmap

1. `vecore`: distance functions with scalar and SIMD versions, plus tests
2. `hnsw`: insert, search, delete (tombstones); recall test against brute force
3. `storage`: WAL append and replay, snapshots, crash-recovery tests
4. `textindex` + `filter`: BM25 and metadata filters
5. `engine`: collections, hybrid search, query planner
6. `server`: HTTP API, middleware, metrics
7. `bench`: SIFT1M and GloVe-100 runs against FAISS HNSW and pgvector; publish results

## License

MIT
