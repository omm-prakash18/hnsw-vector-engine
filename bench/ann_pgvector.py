"""pgvector baseline (HNSW index, same m / ef_construction).

    PGURL=postgresql://postgres:postgres@localhost:5432/postgres python bench/ann_pgvector.py bench/data/sift

Latency includes the local client round trip, which the in-process runners do not pay;
the results note this.
"""

import argparse
import os
import time

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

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
ops, op = ("vector_cosine_ops", "<=>") if cosine else ("vector_l2_ops", "<->")
dim = base.shape[1]

conn = psycopg.connect(os.environ.get("PGURL", "postgresql://postgres:postgres@localhost:5432/postgres"), autocommit=True)
conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
register_vector(conn)
conn.execute("DROP TABLE IF EXISTS items")
conn.execute(f"CREATE TABLE items (id int PRIMARY KEY, label smallint, embedding vector({dim}))")

with conn.cursor().copy("COPY items (id, label, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
    copy.set_types(["int4", "int2", "vector"])
    for i, (v, lab) in enumerate(zip(base, d["labels"])):
        copy.write_row((i, int(lab), v))

conn.execute("SET maintenance_work_mem = '512MB'")
conn.execute(f"SET max_parallel_maintenance_workers = {max(1, (os.cpu_count() or 2) - 1)}")
t0 = time.perf_counter()
conn.execute(f"CREATE INDEX ON items USING hnsw (embedding {ops}) WITH (m = {a.m}, ef_construction = {a.efc})")
build_s = time.perf_counter() - t0
size = conn.execute("SELECT pg_relation_size(indexrelid) FROM pg_index WHERE indrelid = 'items'::regclass AND NOT indisprimary").fetchone()[0]
conn.execute("ANALYZE items")
emit({"system": "pgvector", "kind": "build", "n": len(base), "dim": dim, "threads": os.cpu_count(),
      "build_s": round(build_s, 2), "memory_mb": round(size / 1048576, 1)})

k = 10
cur = conn.cursor()
plain = f"SELECT id FROM items ORDER BY embedding {op} %s LIMIT {k}"
for ef in map(int, a.ef.split(",")):
    conn.execute(f"SET hnsw.ef_search = {ef}")
    r = measure(queries, d["gt"], k, a.runs,
                lambda q: [row[0] for row in cur.execute(plain, (q,), prepare=True).fetchall()])
    emit({"system": "pgvector", "kind": "ann", "ef": ef, **r})

# pgvector 0.8 iterative scans keep reading the index until enough rows pass the filter.
conn.execute("SET hnsw.iterative_scan = relaxed_order")
for pct in (1, 10, 50):
    filtered = f"SELECT id FROM items WHERE label < {pct} ORDER BY embedding {op} %s LIMIT {k}"
    for ef in (64, 128, 256):
        conn.execute(f"SET hnsw.ef_search = {ef}")
        r = measure(queries, d["gt_f"][pct], k, a.runs,
                    lambda q: [row[0] for row in cur.execute(filtered, (q,), prepare=True).fetchall()])
        emit({"system": "pgvector", "kind": "filtered", "selectivity": pct, "ef": ef, "method": "iterative_scan", **r})
