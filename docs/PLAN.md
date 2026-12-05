# Work plan: 5 parts

Each part ends with something that runs and is tested, so the repo is always in a working state. Each part builds on the one before it.

| Part | Name | Modules | Main result |
|---|---|---|---|
| 1 | Foundations + HNSW core | `vecore`, `hnsw` | In-memory ANN index with recall ≥ 0.95 |
| 2 | Durability | `storage` | Data survives crashes and restarts |
| 3 | Keyword search + filters | `textindex`, `filter` | BM25 search and metadata filters |
| 4 | Engine + HTTP API | `engine`, `server` | Running server with hybrid search and middleware |
| 5 | Benchmarks + polish | `bench/` | Recall/QPS charts vs FAISS and pgvector, published |

---

## Part 1: Foundations + HNSW core ✅

**Goal:** a correct, concurrent HNSW index in memory.

Tasks
- CMake project, CI (GitHub Actions: build + test on Linux and Windows, plus ThreadSanitizer and AddressSanitizer)
- `vecore`: `Metric`, `l2_sq`, `dot`, `cosine_distance`, `normalize`, AVX2 versions with runtime CPU detection
- `hnsw`: `random_level`, `search_layer`, `select_neighbors` (heuristic), `insert`, `add_link`, `search`, tombstone delete
- Generation-stamp visited set
- Brute-force search for checking results

Done when
- SIMD and scalar results match (property tests)
- Recall@10 ≥ 0.95 on 10k random vectors with `ef = 64`
- 8-thread concurrent insert gives the same recall as single-thread
- Google Benchmark micro-benchmarks for the distance functions and for search

---

## Part 2: Durability (WAL, snapshots, recovery) ✅

**Goal:** no acknowledged write is ever lost.

Tasks
- WAL record format (`len | crc | lsn | type | payload`), segment files, rotation at 64 MB
- `SyncPolicy`: `Always`, `GroupCommit`, `Never`
- Snapshot writer (temp folder, fsync, atomic rename, MANIFEST with checksums)
- HNSW `to_snapshot` / `from_snapshot`
- `recover`: newest valid snapshot + WAL replay; WAL truncation after a snapshot

Done when
- Kill-the-process test: every acknowledged write is present after restart
- Torn or corrupted WAL tail is detected and recovery stops cleanly
- Corrupted snapshot falls back to the previous one
- Restart of 1M vectors takes seconds, not a full rebuild

---

## Part 3: Keyword search + metadata filters ✅

**Goal:** the two other search inputs, each tested on its own.

Tasks
- `textindex`: tokenizer (lowercase, stop words, stemming), inverted index, BM25 scoring, top-k, delete + compaction
- `filter`: JSON → `FilterExpr` parser, keyword bitmaps, numeric `BTreeMap` ranges, `evaluate`, `selectivity`
- Filter callback support inside `hnsw::search`

Done when
- BM25 scores match a reference implementation (checked against a formula-by-formula reference implementation in the tests) on a small corpus
- Every filter operator has tests, including nested `$and` / `$or` / `$not`
- Bad filters return clear errors

---

## Part 4: Engine + HTTP API ✅

**Goal:** a usable server.

Tasks
- `engine`: `CollectionManager`, `Collection` (upsert, delete, get, search, snapshot), `IdMap`
- Query planner (BM25-only, brute force, filtered HNSW)
- Hybrid search: RRF and weighted fusion
- `server`: cpp-httplib routes and handlers from API.md, error mapping, config loading
- Middleware: request id, tracing, metrics, catch-panic, timeout, body limit, compression, CORS, auth, rate limit, concurrency limit
- Graceful shutdown, Dockerfile

Done when
- Integration tests cover every endpoint, including error codes 400/401/403/404/409/413/429
- `/metrics` shows request counts and latency
- `docker run` starts the server and the README quick-start works end to end

---

## Part 5: Benchmarks + polish ✅

**Goal:** the proof: honest numbers against known systems.

Tasks
- Download SIFT1M and GloVe-100 (ANN-Benchmarks HDF5)
- Runners for this engine, FAISS `IndexHNSWFlat` and pgvector
- `ef_search` sweep, recall@10, QPS, p50/p99, build time, memory
- Filtered search at 1%, 10%, 50% selectivity
- Hybrid quality on BEIR SciFact (nDCG@10)
- Recall-vs-QPS charts, results table in BENCHMARKS.md and README
- Tune planner thresholds from the results

Done when
- Charts and tables are in the repo and reproducible with one script
- README shows the headline numbers and how to run everything
