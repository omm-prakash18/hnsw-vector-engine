# Benchmarks

Recall and speed against **FAISS** (`IndexHNSWFlat`) and **pgvector** (PostgreSQL 17, HNSW index), plus hybrid-search quality on **BEIR SciFact**. Everything is reproducible with one command (see the end).

![SIFT recall vs QPS](../bench/results/sift_recall_qps.png)
![GloVe recall vs QPS](../bench/results/glove_recall_qps.png)

## Takeaways

- **Unfiltered search is on par with FAISS.** Same graph parameters, similar recall at each `ef`; QPS 4% (SIFT) to 16% (GloVe) below FAISS in the final run, ahead of it in the earlier run on a different runner CPU (both are memory-bound beam searches).
- **About 9× pgvector's throughput** at equal recall. Part of that gap is the per-query client round trip pgvector pays and the in-process runners don't.
- **Filtered search:** the planner's exact scan is the right call for small filters. At 1% selectivity it is exact (recall 1.0) and about 50× faster than filtered HNSW. Filtered HNSW wins at 50%. These runs moved the planner's `brute_force_max` from 2,000 to 10,000 matches.
- **Hybrid helps:** on SciFact, weighted fusion reaches nDCG@10 0.732 vs 0.644 vector-only and 0.687 BM25-only; RRF gets 0.716 with no tuning. Over HTTP a hybrid query takes about 1.4 ms p50.
- **Two bugs found by benchmarking and fixed:**
  1. Filtered search stopped only once it had `ef` accepted results, so selective filters walked most of the graph (18 QPS at 1%). It now stops on the full beam, as FAISS does.
  2. The HTTP server had a flat 42 ms latency from Nagle / delayed ACK. It now sets `TCP_NODELAY`.

## Method

- **Data:** the first 100,000 base vectors and 1,000 queries of ANN-Benchmarks SIFT-128 (L2) and GloVe-100 (cosine). Ground truth is recomputed exactly for the subset. `N=1000000 bench/run_all.sh` runs the full sets.
- **Parameters:** M = 16, ef_construction = 200 for every system. Builds use all cores; searches use one thread.
- **Measurement:** ef swept over 16 to 512. For each value: one warm-up pass, then 3 timed passes, reporting the median.
- **Filters:** a random label 0–99 per point; `label < p` keeps p% of points. The HNSW beam is widened as `ef / selectivity` (capped at 1000) for both this engine and FAISS; pgvector uses `hnsw.iterative_scan = relaxed_order`.
- **Hybrid:** the 5,183 SciFact abstracts are embedded with `all-MiniLM-L6-v2`, upserted with their text through the HTTP API, and searched with the 300 test queries.
- **Where it ran:** on a 4-core GitHub Actions runner (`.github/workflows/bench.yml`). Shared CI machines are noisy, so treat differences of about 15% as ties.

## Results

Machine: INTEL(R) XEON(R) PLATINUM 8573C, 4 cores. Date: 2026-12-05. Commit: `5c8eef8`.

### glove (100000 vectors, dim 100), recall@10 vs QPS (1 search thread)

| System | build (s) | ef | recall@10 | QPS | p50 ms | p99 ms |
|---|---|---|---|---|---|---|
| hnsw-vector-engine | 9.68 | 16 | 0.629 | 26319 | 0.036 | 0.068 |
| hnsw-vector-engine | 9.68 | 32 | 0.740 | 15014 | 0.065 | 0.103 |
| hnsw-vector-engine | 9.68 | 64 | 0.831 | 8183 | 0.121 | 0.171 |
| hnsw-vector-engine | 9.68 | 128 | 0.897 | 4410 | 0.229 | 0.310 |
| hnsw-vector-engine | 9.68 | 256 | 0.950 | 2295 | 0.444 | 0.554 |
| hnsw-vector-engine | 9.68 | 512 | 0.980 | 1210 | 0.845 | 1.042 |
| FAISS HNSWFlat | 9.82 | 16 | 0.641 | 23580 | 0.037 | 0.060 |
| FAISS HNSWFlat | 9.82 | 32 | 0.754 | 15746 | 0.057 | 0.088 |
| FAISS HNSWFlat | 9.82 | 64 | 0.838 | 9705 | 0.096 | 0.134 |
| FAISS HNSWFlat | 9.82 | 128 | 0.902 | 5224 | 0.185 | 0.246 |
| FAISS HNSWFlat | 9.82 | 256 | 0.952 | 2739 | 0.358 | 0.432 |
| FAISS HNSWFlat | 9.82 | 512 | 0.977 | 1290 | 0.773 | 0.912 |
| pgvector | 29.95 | 16 | 0.674 | 1945 | 0.489 | 0.833 |
| pgvector | 29.95 | 32 | 0.775 | 1301 | 0.748 | 1.227 |
| pgvector | 29.95 | 64 | 0.858 | 859 | 1.160 | 1.590 |
| pgvector | 29.95 | 128 | 0.917 | 520 | 1.955 | 2.492 |
| pgvector | 29.95 | 256 | 0.962 | 295 | 3.502 | 4.376 |
| pgvector | 29.95 | 512 | 0.986 | 160 | 6.465 | 8.125 |

### glove: filtered search

| System | method | selectivity | ef | recall@10 | QPS | p99 ms |
|---|---|---|---|---|---|---|
| hnsw-vector-engine | hnsw_filtered | 1% | 64 | 0.883 | 716 | 1.749 |
| hnsw-vector-engine | hnsw_filtered | 1% | 128 | 0.883 | 710 | 1.999 |
| hnsw-vector-engine | hnsw_filtered | 1% | 256 | 0.883 | 715 | 2.263 |
| hnsw-vector-engine | brute_force | 1% | 0 | 1.000 | 60496 | 0.025 |
| hnsw-vector-engine | hnsw_filtered | 10% | 64 | 0.957 | 1059 | 1.215 |
| hnsw-vector-engine | hnsw_filtered | 10% | 128 | 0.979 | 694 | 1.788 |
| hnsw-vector-engine | hnsw_filtered | 10% | 256 | 0.979 | 726 | 1.724 |
| hnsw-vector-engine | brute_force | 10% | 0 | 1.000 | 3388 | 0.358 |
| hnsw-vector-engine | hnsw_filtered | 50% | 64 | 0.870 | 4800 | 0.282 |
| hnsw-vector-engine | hnsw_filtered | 50% | 128 | 0.935 | 2462 | 0.513 |
| hnsw-vector-engine | hnsw_filtered | 50% | 256 | 0.973 | 1250 | 1.005 |
| hnsw-vector-engine | brute_force | 50% | 0 | 1.000 | 686 | 1.741 |
| FAISS HNSWFlat | hnsw_filtered | 1% | 64 | 0.906 | 590 | 2.068 |
| FAISS HNSWFlat | hnsw_filtered | 1% | 128 | 0.906 | 587 | 1.995 |
| FAISS HNSWFlat | hnsw_filtered | 1% | 256 | 0.906 | 610 | 1.937 |
| FAISS HNSWFlat | hnsw_filtered | 10% | 64 | 0.960 | 929 | 1.292 |
| FAISS HNSWFlat | hnsw_filtered | 10% | 128 | 0.980 | 580 | 2.040 |
| FAISS HNSWFlat | hnsw_filtered | 10% | 256 | 0.980 | 573 | 2.047 |
| FAISS HNSWFlat | hnsw_filtered | 50% | 64 | 0.877 | 3873 | 0.325 |
| FAISS HNSWFlat | hnsw_filtered | 50% | 128 | 0.934 | 2118 | 0.584 |
| FAISS HNSWFlat | hnsw_filtered | 50% | 256 | 0.969 | 1068 | 1.154 |
| pgvector | iterative_scan | 1% | 64 | 0.927 | 77 | 17.684 |
| pgvector | iterative_scan | 1% | 128 | 0.930 | 75 | 18.621 |
| pgvector | iterative_scan | 1% | 256 | 0.935 | 73 | 19.147 |
| pgvector | iterative_scan | 10% | 64 | 0.818 | 468 | 3.567 |
| pgvector | iterative_scan | 10% | 128 | 0.833 | 435 | 4.431 |
| pgvector | iterative_scan | 10% | 256 | 0.903 | 279 | 4.659 |
| pgvector | iterative_scan | 50% | 64 | 0.826 | 839 | 1.624 |
| pgvector | iterative_scan | 50% | 128 | 0.895 | 499 | 2.611 |
| pgvector | iterative_scan | 50% | 256 | 0.950 | 287 | 6.730 |

### sift (100000 vectors, dim 128), recall@10 vs QPS (1 search thread)

| System | build (s) | ef | recall@10 | QPS | p50 ms | p99 ms |
|---|---|---|---|---|---|---|
| hnsw-vector-engine | 7.85 | 16 | 0.876 | 28107 | 0.035 | 0.057 |
| hnsw-vector-engine | 7.85 | 32 | 0.953 | 16542 | 0.060 | 0.086 |
| hnsw-vector-engine | 7.85 | 64 | 0.988 | 9425 | 0.108 | 0.147 |
| hnsw-vector-engine | 7.85 | 128 | 0.997 | 5164 | 0.197 | 0.255 |
| hnsw-vector-engine | 7.85 | 256 | 0.999 | 2787 | 0.368 | 0.471 |
| hnsw-vector-engine | 7.85 | 512 | 0.999 | 1499 | 0.678 | 0.896 |
| FAISS HNSWFlat | 8.38 | 16 | 0.877 | 24971 | 0.035 | 0.056 |
| FAISS HNSWFlat | 8.38 | 32 | 0.955 | 16434 | 0.055 | 0.095 |
| FAISS HNSWFlat | 8.38 | 64 | 0.991 | 9794 | 0.097 | 0.152 |
| FAISS HNSWFlat | 8.38 | 128 | 0.999 | 5405 | 0.181 | 0.268 |
| FAISS HNSWFlat | 8.38 | 256 | 1.000 | 2836 | 0.349 | 0.482 |
| FAISS HNSWFlat | 8.38 | 512 | 1.000 | 1534 | 0.654 | 0.805 |
| pgvector | 22.35 | 16 | 0.917 | 2232 | 0.447 | 0.616 |
| pgvector | 22.35 | 32 | 0.971 | 1646 | 0.613 | 0.800 |
| pgvector | 22.35 | 64 | 0.993 | 1096 | 0.932 | 1.217 |
| pgvector | 22.35 | 128 | 0.999 | 675 | 1.513 | 2.057 |
| pgvector | 22.35 | 256 | 1.000 | 418 | 2.465 | 3.284 |
| pgvector | 22.35 | 512 | 1.000 | 255 | 4.006 | 5.521 |

### sift: filtered search

| System | method | selectivity | ef | recall@10 | QPS | p99 ms |
|---|---|---|---|---|---|---|
| hnsw-vector-engine | hnsw_filtered | 1% | 64 | 0.935 | 913 | 1.530 |
| hnsw-vector-engine | hnsw_filtered | 1% | 128 | 0.935 | 901 | 1.497 |
| hnsw-vector-engine | hnsw_filtered | 1% | 256 | 0.935 | 927 | 1.454 |
| hnsw-vector-engine | brute_force | 1% | 0 | 1.000 | 50432 | 0.029 |
| hnsw-vector-engine | hnsw_filtered | 10% | 64 | 0.999 | 1344 | 1.049 |
| hnsw-vector-engine | hnsw_filtered | 10% | 128 | 0.999 | 925 | 1.431 |
| hnsw-vector-engine | hnsw_filtered | 10% | 256 | 0.999 | 919 | 1.432 |
| hnsw-vector-engine | brute_force | 10% | 0 | 1.000 | 2768 | 0.402 |
| hnsw-vector-engine | hnsw_filtered | 50% | 64 | 0.997 | 5265 | 0.252 |
| hnsw-vector-engine | hnsw_filtered | 50% | 128 | 0.999 | 2934 | 0.458 |
| hnsw-vector-engine | hnsw_filtered | 50% | 256 | 0.999 | 1546 | 0.861 |
| hnsw-vector-engine | brute_force | 50% | 0 | 1.000 | 454 | 2.541 |
| FAISS HNSWFlat | hnsw_filtered | 1% | 64 | 0.995 | 727 | 1.685 |
| FAISS HNSWFlat | hnsw_filtered | 1% | 128 | 0.995 | 717 | 1.695 |
| FAISS HNSWFlat | hnsw_filtered | 1% | 256 | 0.995 | 723 | 1.661 |
| FAISS HNSWFlat | hnsw_filtered | 10% | 64 | 1.000 | 1110 | 1.111 |
| FAISS HNSWFlat | hnsw_filtered | 10% | 128 | 1.000 | 712 | 1.718 |
| FAISS HNSWFlat | hnsw_filtered | 10% | 256 | 1.000 | 728 | 1.684 |
| FAISS HNSWFlat | hnsw_filtered | 50% | 64 | 0.998 | 4797 | 0.266 |
| FAISS HNSWFlat | hnsw_filtered | 50% | 128 | 1.000 | 2480 | 0.510 |
| FAISS HNSWFlat | hnsw_filtered | 50% | 256 | 1.000 | 1347 | 0.940 |
| pgvector | iterative_scan | 1% | 64 | 0.998 | 111 | 15.901 |
| pgvector | iterative_scan | 1% | 128 | 0.998 | 111 | 15.900 |
| pgvector | iterative_scan | 1% | 256 | 0.999 | 110 | 15.763 |
| pgvector | iterative_scan | 10% | 64 | 0.987 | 603 | 2.795 |
| pgvector | iterative_scan | 10% | 128 | 0.990 | 557 | 3.427 |
| pgvector | iterative_scan | 10% | 256 | 0.998 | 386 | 3.582 |
| pgvector | iterative_scan | 50% | 64 | 0.989 | 1025 | 1.296 |
| pgvector | iterative_scan | 50% | 128 | 0.999 | 658 | 2.241 |
| pgvector | iterative_scan | 50% | 256 | 1.000 | 404 | 3.626 |

### Hybrid search quality: BEIR SciFact (over HTTP)

| Mode | nDCG@10 | QPS (HTTP, 1 client) | p50 ms | p99 ms |
|---|---|---|---|---|
| vector | 0.644 | 926 | 1.07 | 1.31 |
| bm25 | 0.687 | 1168 | 0.87 | 1.06 |
| hybrid_rrf | 0.716 | 713 | 1.41 | 1.72 |
| hybrid_weighted | 0.732 | 732 | 1.37 | 1.64 |

pgvector latency includes a local client round trip per query; the HVE and FAISS runners call the index
in-process. All systems use M = 16, ef_construction = 200 and one search thread.

## Reproduce

```
docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=postgres --shm-size 2g pgvector/pgvector:pg17
pip install -r bench/requirements.txt
bench/run_all.sh                       # N=100000 QUERIES=1000 RUNS=3 by default
```

Or on GitHub: Actions → **bench** → Run workflow; the results come back as the `bench-results` artifact.
Raw rows: `bench/results/*.jsonl`, combined: `bench/results/results.json`.
