# hnsw-vector-engine

A vector search engine written from scratch in C++20. It has its own HNSW index, a write-ahead log for durability, hybrid search (BM25 keywords plus vectors), metadata filtering, and a small HTTP API.

No Pinecone, no FAISS inside the engine. FAISS and pgvector are used only as baselines in the benchmarks.

> Status: **all 5 parts done.** Live site: **https://hnsw-vector-engine.vercel.app**
>
> SIFT-100k, one search thread: recall@10 **0.988 at ~9.4k QPS** (FAISS HNSWFlat: 0.991 at ~9.8k; pgvector: 0.993 at ~1.1k). Hybrid BM25 + vector on BEIR SciFact: **nDCG@10 0.732** vs 0.644 vector-only. Full tables and charts: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Build and test

Needs CMake ≥ 3.24 and a C++20 compiler (MSVC 2022+, GCC 12+, Clang 15+).

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHVE_BUILD_BENCH=ON
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

Benchmarks: run `build/hve_bench` (`build/Release/hve_bench.exe` on Windows).

## Run the server

```
HVE_API_KEY=change-me-to-a-long-key ./build/hve_server            # or --config server.json
curl -s localhost:8080/health
curl -s -H "Authorization: Bearer change-me-to-a-long-key" -d '{"name":"docs","dim":3}' localhost:8080/v1/collections
```

Docker: `docker build -t hve . && docker run -p 8080:8080 -v hve-data:/data -e HVE_API_KEY=... hve`. See [docs/API.md](docs/API.md).

## Why

Vector databases are central to every RAG system, but most projects only call one. This project builds the core parts:

| Part | What it does |
|---|---|
| HNSW graph index | Approximate nearest neighbour search in roughly O(log n) |
| Write-ahead log + snapshots | Data survives crashes and restarts |
| BM25 inverted index | Keyword search |
| Hybrid fusion (RRF / weighted) | Merges keyword and vector results |
| Metadata filtering | `where: {"lang": "en", "year": {"$gte": 2020}}` during the graph walk |
| HTTP API (cpp-httplib + own middleware chain) | Collections, upsert, delete, search, stats |

## Website

`web/` is a Vite + three.js site with an animated 3D HNSW graph that runs a real search in the browser, the middleware pipeline, the benchmark charts and API examples. `npm --prefix web ci && npm --prefix web run dev` runs it locally. It's deployed on Vercel.

## Documents

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): components, data flow, every module and its main functions, middleware stack, storage format, concurrency
- [docs/API.md](docs/API.md): HTTP endpoints with request and response examples
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): how recall and speed are measured against FAISS and pgvector

## Layout

```
hnsw-vector-engine/
├── CMakeLists.txt
├── include/hve/               # public headers, one folder per module
├── src/
│   ├── vecore/                # distance functions (scalar + AVX2)
│   ├── hnsw/                  # HNSW graph index
│   ├── textindex/             # tokenizer + BM25 inverted index
│   ├── filter/                # metadata store + filter expressions
│   ├── storage/               # WAL, snapshots, recovery
│   ├── engine/                # collections, hybrid search, query planner
│   └── server/                # HTTP API + middleware chain
├── tests/                     # GoogleTest
├── bench/                     # Google Benchmark + FAISS/pgvector baselines (Python)
└── docs/
```

## Roadmap

The work is split into 5 parts (details and "done when" checks in [docs/PLAN.md](docs/PLAN.md)):

1. **Foundations + HNSW core**: `vecore`, `hnsw` ✅
2. **Durability**: `storage` (WAL, snapshots, recovery) ✅
3. **Keyword search + filters**: `textindex`, `filter` ✅
4. **Engine + HTTP API**: `engine`, `server` ✅
5. **Benchmarks + polish**: FAISS and pgvector comparison, website ✅

## License

MIT
