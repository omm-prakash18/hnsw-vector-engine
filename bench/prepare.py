"""Download an ANN-Benchmarks dataset and write the files the runners read.

    python bench/prepare.py sift  --n 100000 --queries 1000 --out bench/data/sift
    python bench/prepare.py glove --n 100000 --queries 1000 --out bench/data/glove

Takes the first --n base vectors and --queries query vectors. Ground truth is recomputed
exactly for that subset (the HDF5 file's own neighbours are for the full set), plus filtered
ground truth for 1%, 10% and 50% selectivity using a random label 0..99 per point.
"""

import argparse
import json
import os
import urllib.request

import h5py
import numpy as np

URLS = {
    "sift": ("https://ann-benchmarks.com/sift-128-euclidean.hdf5", "l2"),
    "glove": ("https://ann-benchmarks.com/glove-100-angular.hdf5", "cosine"),
}


def write_vecs(path, arr, dtype):
    arr = np.ascontiguousarray(arr, dtype=dtype)
    n, d = arr.shape
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = arr.view(np.int32) if dtype == np.float32 else arr
    out.tofile(path)


def exact_topk(base, queries, k, metric, mask=None):
    """Exact top-k ids, in blocks so memory stays small."""
    if metric == "cosine":
        base = base / np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
        queries = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    ids = np.arange(len(base)) if mask is None else np.nonzero(mask)[0]
    b = base[ids]
    bn = (b * b).sum(1)
    res = []
    for s in range(0, len(queries), 256):
        q = queries[s : s + 256]
        if metric == "cosine":
            d = -(q @ b.T)
        else:
            d = bn[None, :] - 2 * (q @ b.T)
        kk = min(k, len(ids))
        part = np.argpartition(d, kk - 1, axis=1)[:, :kk]
        order = np.take_along_axis(d, part, 1).argsort(1)
        res.append(ids[np.take_along_axis(part, order, 1)])
    return np.vstack(res).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=URLS)
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="bench/data/raw")
    a = ap.parse_args()

    url, metric = URLS[a.dataset]
    os.makedirs(a.cache, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    raw = os.path.join(a.cache, os.path.basename(url))
    if not os.path.exists(raw):
        print("downloading", url)
        req = urllib.request.Request(url, headers={"User-Agent": "hve-bench/1.0 (+https://github.com/omm-prakash18/hnsw-vector-engine)"})
        with urllib.request.urlopen(req, timeout=600) as r, open(raw + ".part", "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        os.replace(raw + ".part", raw)

    with h5py.File(raw, "r") as f:
        n = min(a.n, f["train"].shape[0])
        base = np.asarray(f["train"][:n], dtype=np.float32)
        queries = np.asarray(f["test"][: a.queries], dtype=np.float32)

    labels = np.random.default_rng(7).integers(0, 100, size=n, dtype=np.uint8)
    write_vecs(os.path.join(a.out, "base.fvecs"), base, np.float32)
    write_vecs(os.path.join(a.out, "query.fvecs"), queries, np.float32)
    labels.tofile(os.path.join(a.out, "labels.u8"))
    write_vecs(os.path.join(a.out, "gt.ivecs"), exact_topk(base, queries, 100, metric), np.int32)
    for pct in (1, 10, 50):
        gt = exact_topk(base, queries, 10, metric, labels < pct)
        write_vecs(os.path.join(a.out, f"gt_f{pct}.ivecs"), gt, np.int32)
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump({"dataset": a.dataset, "metric": metric, "n": n, "queries": len(queries), "dim": base.shape[1]}, f)
    print(f"{a.dataset}: {n} x {base.shape[1]}, {len(queries)} queries, metric {metric} -> {a.out}")


if __name__ == "__main__":
    main()
