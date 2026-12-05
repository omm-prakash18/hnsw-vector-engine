#!/usr/bin/env bash
# Runs every benchmark and writes bench/results/. One command, Linux:
#
#   docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg17
#   pip install -r bench/requirements.txt
#   bench/run_all.sh            # N=100000 QUERIES=1000 by default
#
# Set N=1000000 for the full SIFT1M / GloVe sets (needs ~8 GB RAM and much longer).
set -euo pipefail
cd "$(dirname "$0")/.."

N=${N:-100000}
QUERIES=${QUERIES:-1000}
RUNS=${RUNS:-3}
OUT=bench/results
mkdir -p "$OUT"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHVE_BUILD_TESTS=OFF -DHVE_BUILD_BENCH=ON
cmake --build build --parallel --target hve_ann hve_server

python3 - <<EOF > "$OUT/env.json"
import json, os, platform, subprocess, datetime
cpu = platform.processor()
try:
    cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
except Exception:
    pass
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print(json.dumps({"cpu": cpu, "cores": os.cpu_count(), "date": datetime.date.today().isoformat(),
                  "commit": commit, "n": $N, "queries": $QUERIES}))
EOF

for ds in sift glove; do
  python3 bench/prepare.py "$ds" --n "$N" --queries "$QUERIES" --out "bench/data/$ds"
  : > "$OUT/$ds.jsonl"
  ./build/hve_ann "bench/data/$ds" --runs "$RUNS" | tee -a "$OUT/$ds.jsonl"
  (cd bench && python3 ann_faiss.py "data/$ds" --runs "$RUNS") | tee -a "$OUT/$ds.jsonl"
  (cd bench && python3 ann_pgvector.py "data/$ds" --runs "$RUNS") | tee -a "$OUT/$ds.jsonl"
done

# Hybrid quality, end to end over HTTP.
DATA=$(mktemp -d)
HVE_DATA_DIR="$DATA" HVE_BIND=127.0.0.1:8080 HVE_LOG_REQUESTS=0 HVE_WAL_SYNC=never ./build/hve_server &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true; rm -rf "$DATA"' EXIT
for _ in $(seq 50); do curl -sf localhost:8080/health >/dev/null && break; sleep 0.2; done
python3 bench/hybrid_scifact.py --url http://127.0.0.1:8080 | tee "$OUT/scifact.jsonl"

python3 bench/plot.py "$OUT"
