"""FAISS IndexHNSWFlat baseline with the same M / efConstruction as the engine.

    python bench/ann_faiss.py bench/data/sift [--runs 3]
"""

import argparse
import time

import faiss
import numpy as np

from common import emit, load, measure

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--m", type=int, default=16)
ap.add_argument("--efc", type=int, default=200)
ap.add_argument("--ef", default="16,32,64,128,256,512")
ap.add_argument("--runs", type=int, default=3)
a = ap.parse_args()

d = load(a.data)
base, queries = d["base"], d["queries"]
cosine = d["meta"]["metric"] == "cosine"
if cosine:
    base = base / np.linalg.norm(base, axis=1, keepdims=True).clip(1e-12)
    queries = queries / np.linalg.norm(queries, axis=1, keepdims=True).clip(1e-12)
base = np.ascontiguousarray(base, dtype=np.float32)
queries = np.ascontiguousarray(queries, dtype=np.float32)

index = faiss.IndexHNSWFlat(base.shape[1], a.m, faiss.METRIC_INNER_PRODUCT if cosine else faiss.METRIC_L2)
index.hnsw.efConstruction = a.efc
t0 = time.perf_counter()
index.add(base)  # FAISS builds with all OpenMP threads
build_s = time.perf_counter() - t0
emit({"system": "faiss", "kind": "build", "n": len(base), "dim": base.shape[1], "threads": faiss.omp_get_max_threads(),
      "build_s": round(build_s, 2), "memory_mb": None})

faiss.omp_set_num_threads(1)  # one search thread, same as the other runners
k = 10
for ef in map(int, a.ef.split(",")):
    params = faiss.SearchParametersHNSW(efSearch=ef)
    r = measure(queries, d["gt"], k, a.runs, lambda q: index.search(q[None, :], k, params=params)[1][0])
    emit({"system": "faiss", "kind": "ann", "ef": ef, **r})

for pct in (1, 10, 50):
    allowed = np.nonzero(d["labels"] < pct)[0].astype(np.int64)
    sel = faiss.IDSelectorBatch(allowed)
    for ef in (64, 128, 256):
        wide = min(1000, max(ef, int(ef / (len(allowed) / len(base)))))
        params = faiss.SearchParametersHNSW(efSearch=wide, sel=sel)
        r = measure(queries, d["gt_f"][pct], k, a.runs, lambda q: index.search(q[None, :], k, params=params)[1][0])
        emit({"system": "faiss", "kind": "filtered", "selectivity": pct, "ef": ef, "method": "hnsw_filtered", **r})
