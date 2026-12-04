# Benchmarks plan

Goal: show honest recall and speed numbers against well-known baselines on public data.

## Datasets

| Dataset | Size | Dim | Metric | Source |
|---|---|---|---|---|
| SIFT1M | 1,000,000 base / 10,000 queries | 128 | L2 | ANN-Benchmarks (`sift-128-euclidean.hdf5`) |
| GloVe-100 | 1,183,514 base / 10,000 queries | 100 | cosine | ANN-Benchmarks (`glove-100-angular.hdf5`) |

Both files include exact ground-truth neighbours, so recall needs no extra computation.

## Systems compared

| System | Setup |
|---|---|
| hnsw-vector-engine | In-process (C++ library) and over HTTP |
| FAISS `IndexHNSWFlat` | Python, same `M = 16`, `efConstruction = 200` |
| pgvector | PostgreSQL 16, `CREATE INDEX ... USING hnsw (embedding vector_l2_ops) WITH (m = 16, ef_construction = 200)` for SIFT; `vector_cosine_ops` for GloVe. Search width set with `SET hnsw.ef_search = ...` |

## Metrics

- **Recall@10**: share of the true top-10 found
- **QPS**: single thread and all threads
- **Latency**: p50, p95, p99
- **Build time** and **peak memory**

## Method

1. Build each index with the same parameters on the same machine (CPU model and core count recorded).
2. Sweep `ef_search` over 16, 32, 64, 128, 256, 512.
3. For each value: run all 10,000 queries 3 times after one warm-up run; report the median.
4. Plot recall@10 (x) against QPS (y, log scale) for each system.
5. Extra runs: filtered search at 1%, 10%, 50% selectivity, and hybrid search quality on a text dataset (BEIR SciFact, nDCG@10).

## Runner

`bench/` will hold:

- `run_engine.cpp`: runner for this engine (reads the HDF5 files converted to `.fvecs`)
- `run_faiss.py`, `run_pgvector.py`: baselines
- `plot.py`: draws the recall-vs-QPS chart into `bench/results/`

Results will be added here once the engine is built.
