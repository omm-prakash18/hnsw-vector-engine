"""Turns bench/results/*.jsonl into charts, a Markdown table and one JSON file for the website.

    python bench/plot.py bench/results
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"hve": "#7c5cff", "faiss": "#1f9d8b", "pgvector": "#e5734a"}
NAMES = {"hve": "hnsw-vector-engine", "faiss": "FAISS HNSWFlat", "pgvector": "pgvector"}

out = sys.argv[1] if len(sys.argv) > 1 else "bench/results"
rows = {}
env = {}
for path in sorted(glob.glob(os.path.join(out, "*.jsonl"))):
    ds = os.path.basename(path).split(".")[0]
    for line in open(path):
        line = line.strip()
        if line.startswith("{"):
            r = json.loads(line)
            if r not in rows.setdefault(ds, []):  # a rerun appends again; keep one copy
                rows[ds].append(r)
if os.path.exists(os.path.join(out, "env.json")):
    env = json.load(open(os.path.join(out, "env.json")))

md = ["# Benchmark results", ""]
if env:
    md += [f"Machine: {env.get('cpu', '?')}, {env.get('cores', '?')} cores. Date: {env.get('date', '?')}. "
           f"Commit: `{env.get('commit', '?')[:7]}`.", ""]

for ds, rs in rows.items():
    if ds == "scifact":
        continue
    meta = next((r for r in rs if r.get("kind") == "build"), {})
    md += [f"## {ds} ({meta.get('n', '?')} vectors, dim {meta.get('dim', '?')}), recall@10 vs QPS (1 search thread)", ""]
    md += ["| System | build (s) | ef | recall@10 | QPS | p50 ms | p99 ms |", "|---|---|---|---|---|---|---|"]
    plt.figure(figsize=(7, 4.5))
    for sysname in ("hve", "faiss", "pgvector"):
        b = next((r for r in rs if r["system"] == sysname and r["kind"] == "build"), None)
        ann = [r for r in rs if r["system"] == sysname and r["kind"] == "ann"]
        if not ann:
            continue
        for r in ann:
            md.append(f"| {NAMES[sysname]} | {b['build_s'] if b else '-'} | {r['ef']} | {r['recall']:.3f} | "
                      f"{r['qps']:.0f} | {r['p50_ms']:.3f} | {r['p99_ms']:.3f} |")
        plt.plot([r["recall"] for r in ann], [r["qps"] for r in ann], "o-", color=COLORS[sysname], label=NAMES[sysname])
    plt.yscale("log")
    plt.xlabel("recall@10")
    plt.ylabel("queries per second (log)")
    plt.title(f"{ds}: recall vs speed")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, f"{ds}_recall_qps.png"), dpi=130)
    plt.close()

    filt = [r for r in rs if r["kind"] == "filtered"]
    if filt:
        md += ["", f"### {ds}: filtered search", "",
               "| System | method | selectivity | ef | recall@10 | QPS | p99 ms |", "|---|---|---|---|---|---|---|"]
        for r in filt:
            md.append(f"| {NAMES[r['system']]} | {r['method']} | {r['selectivity']}% | {r['ef']} | {r['recall']:.3f} | "
                      f"{r['qps']:.0f} | {r['p99_ms']:.3f} |")
    md.append("")

if "scifact" in rows:
    md += ["## Hybrid search quality: BEIR SciFact (over HTTP)", "",
           "| Mode | nDCG@10 | QPS (HTTP, 1 client) | p50 ms | p99 ms |", "|---|---|---|---|---|"]
    for r in rows["scifact"]:
        if r.get("kind") == "hybrid":
            md.append(f"| {r['mode']} | {r['ndcg10']:.3f} | {r['qps_http']:.0f} | {r['p50_ms']:.2f} | {r['p99_ms']:.2f} |")
    md.append("")

md += ["pgvector latency includes a local client round trip per query; the HVE and FAISS runners call the index",
       "in-process. All systems use M = 16, ef_construction = 200 and one search thread.", ""]
open(os.path.join(out, "results.md"), "w").write("\n".join(md))
json.dump({"env": env, "datasets": rows}, open(os.path.join(out, "results.json"), "w"), indent=1)
print("\n".join(md))
