"""Hybrid search quality on BEIR SciFact, through the running HTTP server.

    hve_server &                       # HVE_API_KEY=... if auth is on
    python bench/hybrid_scifact.py --url http://127.0.0.1:8080 [--key KEY]

Embeds the 5,183 abstracts with all-MiniLM-L6-v2, upserts them with their text, then runs
the 300 test queries as vector-only, BM25-only, hybrid RRF and hybrid weighted searches and
reports nDCG@10 for each, plus HTTP search QPS and latency.
"""

import argparse
import io
import json
import math
import os
import time
import urllib.request
import zipfile

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--key", default=os.environ.get("HVE_API_KEY", ""))
ap.add_argument("--cache", default="bench/data/raw")
a = ap.parse_args()

os.makedirs(a.cache, exist_ok=True)
zpath = os.path.join(a.cache, "scifact.zip")
if not os.path.exists(zpath):
    req = urllib.request.Request(URL, headers={"User-Agent": "hve-bench/1.0"})
    with urllib.request.urlopen(req, timeout=600) as r, open(zpath, "wb") as f:
        f.write(r.read())
z = zipfile.ZipFile(zpath)
corpus = [json.loads(l) for l in z.open("scifact/corpus.jsonl")]
queries = {q["_id"]: q["text"] for q in map(json.loads, z.open("scifact/queries.jsonl"))}
qrels = {}
for line in io.TextIOWrapper(z.open("scifact/qrels/test.tsv")).read().splitlines()[1:]:
    qid, did, score = line.split("\t")
    qrels.setdefault(qid, {})[did] = int(score)

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
doc_vecs = model.encode([d["title"] + " " + d["text"] for d in corpus], batch_size=64, normalize_embeddings=True,
                        show_progress_bar=False)
test_ids = list(qrels)
q_vecs = model.encode([queries[q] for q in test_ids], normalize_embeddings=True, show_progress_bar=False)

s = requests.Session()
if a.key:
    s.headers["Authorization"] = f"Bearer {a.key}"
s.delete(f"{a.url}/v1/collections/scifact")
r = s.post(f"{a.url}/v1/collections", json={"name": "scifact", "dim": doc_vecs.shape[1], "metric": "cosine",
                                             "text_fields": ["title", "body"]})
r.raise_for_status()
t0 = time.perf_counter()
for i in range(0, len(corpus), 500):
    pts = [{"id": d["_id"], "vector": v.tolist(), "text": {"title": d["title"], "body": d["text"]}}
           for d, v in zip(corpus[i : i + 500], doc_vecs[i : i + 500])]
    s.post(f"{a.url}/v1/collections/scifact/points", json={"points": pts}).raise_for_status()
upsert_s = time.perf_counter() - t0


def ndcg10(ranked, rel):
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


modes = {
    "vector": lambda q, v: {"vector": v},
    "bm25": lambda q, v: {"text": q},
    "hybrid_rrf": lambda q, v: {"vector": v, "text": q, "fusion": {"type": "rrf", "k": 60}},
    "hybrid_weighted": lambda q, v: {"vector": v, "text": q, "fusion": {"type": "weighted", "alpha": 0.5}},
}
print(json.dumps({"system": "hve", "kind": "hybrid_build", "docs": len(corpus), "upsert_s": round(upsert_s, 2)}))
for name, body in modes.items():
    scores, lat = [], []
    for qid, v in zip(test_ids, q_vecs):
        t = time.perf_counter()
        res = s.post(f"{a.url}/v1/collections/scifact/search",
                     json={**body(queries[qid], v.tolist()), "k": 10, "with_metadata": False})
        lat.append((time.perf_counter() - t) * 1000)
        res.raise_for_status()
        scores.append(ndcg10([h["id"] for h in res.json()["hits"]], qrels[qid]))
    print(json.dumps({"system": "hve", "kind": "hybrid", "mode": name, "ndcg10": round(float(np.mean(scores)), 4),
                      "qps_http": round(1000 / float(np.mean(lat)), 1), "p50_ms": round(float(np.percentile(lat, 50)), 3),
                      "p99_ms": round(float(np.percentile(lat, 99)), 3)}), flush=True)
