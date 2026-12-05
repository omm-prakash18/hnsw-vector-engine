"""Shared helpers for the Python benchmark runners."""

import json
import os
import time

import numpy as np


def read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=np.int32)
    d = raw[0]
    rows = raw.reshape(-1, d + 1)[:, 1:]
    return rows.view(np.float32).copy() if dtype == np.float32 else rows.copy()


def load(data_dir):
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    return {
        "meta": meta,
        "base": read_vecs(os.path.join(data_dir, "base.fvecs"), np.float32),
        "queries": read_vecs(os.path.join(data_dir, "query.fvecs"), np.float32),
        "gt": read_vecs(os.path.join(data_dir, "gt.ivecs"), np.int32),
        "labels": np.fromfile(os.path.join(data_dir, "labels.u8"), dtype=np.uint8),
        "gt_f": {p: read_vecs(os.path.join(data_dir, f"gt_f{p}.ivecs"), np.int32) for p in (1, 10, 50)},
    }


def run_queries(queries, gt, k, search):
    """One pass over all queries on this thread. search(q) -> list of ids."""
    lat = np.empty(len(queries))
    found = 0
    denom = 0
    t0 = time.perf_counter()
    for i, q in enumerate(queries):
        s = time.perf_counter()
        ids = search(q)
        lat[i] = (time.perf_counter() - s) * 1000
        truth = set(gt[i][:k].tolist())
        denom += min(k, len(truth))
        found += sum(1 for x in ids if x in truth)
    secs = time.perf_counter() - t0
    return {
        "recall": found / denom if denom else 1.0,
        "qps": len(queries) / secs,
        "p50_ms": float(np.percentile(lat, 50)),
        "p99_ms": float(np.percentile(lat, 99)),
    }


def measure(queries, gt, k, runs, search):
    """Median (by QPS) of `runs` passes after one warm-up pass."""
    run_queries(queries, gt, k, search)
    rs = sorted((run_queries(queries, gt, k, search) for _ in range(runs)), key=lambda r: r["qps"])
    return rs[len(rs) // 2]


def emit(obj):
    print(json.dumps(obj), flush=True)
