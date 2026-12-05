import { startScene } from "./scene.js";

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// ---- hero -------------------------------------------------------------------
try {
  startScene($("#scene"), {
    onHops: (hops, n) => { $("#hops").textContent = `${hops} distance checks out of ${n} points`; },
  });
} catch (e) {
  $("#scene").remove(); // no WebGL: the page still works without the animation
  console.warn("WebGL unavailable", e);
}

// ---- pipeline -----------------------------------------------------------------
const MW = [
  ["RequestId", "Keeps a sane X-Request-Id from the client or makes a UUIDv7, and echoes it back."],
  ["AccessLog", "Writes one JSON line per request: route, status, latency, key name. Never the key."],
  ["Metrics", "Prometheus counters, a latency histogram and points per collection at /metrics."],
  ["Cors", "Allow-listed origins only; answers preflight requests with 204."],
  ["Recover", "Turns every exception into a JSON error with a stable code. 500s hide internals."],
  ["BodyLimit", "Rejects bodies over the limit with 413 before anything parses them."],
  ["Auth", "Bearer keys stored as SHA-256 and compared in constant time. Roles: read < write < admin."],
  ["RateLimit", "Token bucket per key with separate read and write budgets. 429 + Retry-After."],
  ["Timeout", "Sets the deadline the search checks between steps. 408 when it passes."],
  ["Concurrency", "Caps heavy requests in flight so latency stays flat under load. 503 when full."],
];
const pipe = $("#pipe");
pipe.innerHTML =
  
  MW.map(([n], i) => `<button class="mw" data-i="${i}" style="--i:${i}"><span>${i + 1}</span>${n}</button>`).join("") +
  `<div class="mw sink">Collection</div>`;
pipe.addEventListener("pointerover", (e) => {
  const b = e.target.closest(".mw[data-i]");
  if (b) $("#pipe-desc").innerHTML = `<b>${MW[b.dataset.i][0]}</b>: ${esc(MW[b.dataset.i][1])}`;
});
pipe.addEventListener("focusin", (e) => {
  const b = e.target.closest(".mw[data-i]");
  if (b) $("#pipe-desc").innerHTML = `<b>${MW[b.dataset.i][0]}</b>: ${esc(MW[b.dataset.i][1])}`;
});

// ---- code samples ---------------------------------------------------------------
const CODE = {
  Docker: `docker build -t hve .
docker run -p 8080:8080 -v hve-data:/data \\
  -e HVE_API_KEY=change-me-to-a-long-key hve`,
  curl: `KEY=change-me-to-a-long-key
curl -s localhost:8080/v1/collections -H "Authorization: Bearer $KEY" \\
  -d '{"name":"docs","dim":3,"metric":"cosine","text_fields":["title"]}'

curl -s localhost:8080/v1/collections/docs/points -H "Authorization: Bearer $KEY" -d '{
  "points":[{"id":"a","vector":[0.1,0.9,0.2],
             "text":{"title":"graphs for nearest neighbour search"},
             "metadata":{"lang":"en","year":2024}}]}'

curl -s localhost:8080/v1/collections/docs/search -H "Authorization: Bearer $KEY" -d '{
  "vector":[0.1,0.8,0.3], "text":"neighbour graphs", "k":5,
  "filter":{"year":{"$gte":2020}}, "fusion":{"type":"rrf"}}'`,
  Python: `import requests

s = requests.Session()
s.headers["Authorization"] = "Bearer change-me-to-a-long-key"
base = "http://localhost:8080/v1/collections"

s.post(base, json={"name": "docs", "dim": 3})
s.post(f"{base}/docs/points", json={"points": [
    {"id": "a", "vector": [0.1, 0.9, 0.2], "metadata": {"lang": "en"}}]})
hits = s.post(f"{base}/docs/search", json={
    "vector": [0.1, 0.8, 0.3], "k": 5, "filter": {"lang": "en"}}).json()
print(hits["plan"], hits["hits"])`,
  "Build from source": `git clone https://github.com/omm-prakash18/hnsw-vector-engine
cd hnsw-vector-engine
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
HVE_API_KEY=change-me-to-a-long-key ./build/hve_server`,
};
const ct = $("#code-tabs");
ct.innerHTML = Object.keys(CODE).map((k, i) => `<button class="tab${i ? "" : " on"}">${k}</button>`).join("");
$("#code").textContent = CODE.Docker;
ct.addEventListener("click", (e) => {
  if (!e.target.matches(".tab")) return;
  ct.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t === e.target));
  $("#code").textContent = CODE[e.target.textContent];
});

// ---- benchmarks -------------------------------------------------------------------
const SYS = {
  hve: { name: "hnsw-vector-engine", color: "#8b6cff" },
  faiss: { name: "FAISS HNSWFlat", color: "#22d3b5" },
  pgvector: { name: "pgvector", color: "#ff8a5b" },
};

function stat(value, label) {
  return `<div class="stat"><div class="v">${value}</div><div class="l">${label}</div></div>`;
}

function drawChart(rows) {
  const svg = $("#chart");
  const W = 720, H = 420, m = { l: 70, r: 20, t: 20, b: 50 };
  const ann = rows.filter((r) => r.kind === "ann");
  if (!ann.length) { svg.innerHTML = ""; return; }
  const xs = ann.map((r) => r.recall), ys = ann.map((r) => r.qps);
  const x0 = Math.max(0, Math.floor(Math.min(...xs) * 20) / 20), x1 = 1;
  const y0 = Math.pow(10, Math.floor(Math.log10(Math.min(...ys)))), y1 = Math.pow(10, Math.ceil(Math.log10(Math.max(...ys))));
  const X = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((Math.log10(v) - Math.log10(y0)) / (Math.log10(y1) - Math.log10(y0))) * (H - m.t - m.b);
  let g = "";
  for (let v = x0; v <= x1 + 1e-9; v += 0.05) {
    g += `<line class="grid" x1="${X(v)}" x2="${X(v)}" y1="${m.t}" y2="${H - m.b}"/><text class="ax" x="${X(v)}" y="${H - m.b + 18}" text-anchor="middle">${v.toFixed(2)}</text>`;
  }
  for (let v = y0; v <= y1 * 1.0001; v *= 10) {
    g += `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text class="ax" x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${v >= 1000 ? v / 1000 + "k" : v}</text>`;
  }
  g += `<text class="axl" x="${(W + m.l) / 2}" y="${H - 8}" text-anchor="middle">recall@10 →</text>`;
  g += `<text class="axl" transform="translate(16 ${(H - m.b) / 2}) rotate(-90)" text-anchor="middle">queries / second (log) →</text>`;
  let legend = "";
  Object.entries(SYS).forEach(([k, s], i) => {
    const pts = ann.filter((r) => r.system === k).sort((a, b) => a.ef - b.ef);
    if (!pts.length) return;
    const d = pts.map((r, j) => `${j ? "L" : "M"}${X(r.recall).toFixed(1)},${Y(r.qps).toFixed(1)}`).join("");
    g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.5" class="line" style="--len:2000"/>`;
    g += pts.map((r) => `<circle cx="${X(r.recall)}" cy="${Y(r.qps)}" r="5" fill="${s.color}" data-tip="${esc(
      `${s.name} · ef ${r.ef}<br>recall ${r.recall.toFixed(3)} · ${Math.round(r.qps).toLocaleString()} QPS<br>p50 ${r.p50_ms.toFixed(3)} ms · p99 ${r.p99_ms.toFixed(3)} ms`)}"/>`).join("");
    legend += `<g transform="translate(${m.l + 14} ${m.t + 14 + i * 20})"><rect width="12" height="12" rx="3" fill="${s.color}"/><text class="lg" x="18" y="10">${s.name}</text></g>`;
  });
  svg.innerHTML = g + legend;
}

function table(head, rows) {
  return `<table><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows
    .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

function showDataset(data, ds) {
  const rows = data.datasets[ds];
  drawChart(rows);
  const best = {};
  for (const r of rows.filter((r) => r.kind === "filtered")) {
    const key = r.system + r.selectivity;
    if (!best[key] || r.recall > best[key].recall + 0.005 || (Math.abs(r.recall - best[key].recall) <= 0.005 && r.qps > best[key].qps)) best[key] = r;
  }
  $("#filtered").innerHTML = table(
    ["selectivity", "system", "method", "recall@10", "QPS"],
    Object.values(best).sort((a, b) => a.selectivity - b.selectivity || a.system.localeCompare(b.system))
      .map((r) => [`${r.selectivity}%`, SYS[r.system].name, r.method, r.recall.toFixed(3), Math.round(r.qps).toLocaleString()]),
  );
  const builds = rows.filter((r) => r.kind === "build");
  const meta = builds[0];
  $("#bench-sub").textContent = `${ds.toUpperCase()}: ${meta?.n?.toLocaleString()} vectors, ${meta?.dim} dims. Same parameters for every system (M = 16, ef_construction = 200, one search thread). Build: ${builds
    .map((b) => `${SYS[b.system].name} ${b.build_s}s`).join(" · ")}.`;
}

async function loadBench() {
  let data;
  try {
    const r = await fetch("/results.json", { cache: "no-cache" });
    data = r.ok ? await r.json() : null;
  } catch { data = null; }
  const names = data ? Object.keys(data.datasets).filter((d) => d !== "scifact").sort((a, b) => (b === "sift") - (a === "sift")) : [];
  if (!names.length) {
    $("#bench-note").textContent = "Results appear here after the benchmark workflow runs (bench/run_all.sh).";
    $("#stats").innerHTML = stat("103", "unit tests") + stat("4", "CI jobs incl. ASan + TSan") + stat("0", "vector libraries used") + stat("C++20", "from scratch");
    return;
  }
  const tabs = $("#ds-tabs");
  tabs.innerHTML = names.map((n, i) => `<button class="tab${i ? "" : " on"}">${n}</button>`).join("");
  tabs.addEventListener("click", (e) => {
    if (!e.target.matches(".tab")) return;
    tabs.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t === e.target));
    showDataset(data, e.target.textContent);
  });
  showDataset(data, names[0]);

  const hy = (data.datasets.scifact || []).filter((r) => r.kind === "hybrid");
  $("#hybrid").innerHTML = hy.length
    ? table(["mode", "nDCG@10", "QPS (HTTP)", "p99 ms"], hy.map((r) => [r.mode.replace("_", " "), r.ndcg10.toFixed(3), Math.round(r.qps_http), r.p99_ms.toFixed(1)]))
    : "<p class='note'>Not run yet.</p>";

  // Headline numbers.
  const first = data.datasets[names[0]];
  const at = first.filter((r) => r.system === "hve" && r.kind === "ann").sort((a, b) => a.ef - b.ef);
  const pick = at.find((r) => r.recall >= 0.95) || at.at(-1);
  const bestHy = hy.reduce((a, b) => (b.ndcg10 > (a?.ndcg10 ?? -1) ? b : a), null);
  $("#stats").innerHTML =
    stat(pick ? pick.recall.toFixed(3) : "–", `recall@10 on ${names[0]} (ef ${pick?.ef})`) +
    stat(pick ? Math.round(pick.qps).toLocaleString() : "–", "queries / s, one thread") +
    stat(pick ? `${pick.p99_ms.toFixed(2)} ms` : "–", "p99 latency") +
    stat(bestHy ? bestHy.ndcg10.toFixed(3) : "–", `nDCG@10 SciFact (${bestHy?.mode.replace("_", " ") ?? "hybrid"})`);
  const env = data.env || {};
  $("#bench-note").textContent = `Run on ${env.cpu || "a GitHub Actions runner"} (${env.cores || "?"} cores), ${env.date || ""}, commit ${(env.commit || "").slice(0, 7)}. pgvector latency includes a local client round trip; the others run in-process.`;
}

const tip = $("#tip");
$("#chart").addEventListener("pointermove", (e) => {
  const t = e.target.dataset?.tip;
  if (!t) { tip.style.opacity = 0; return; }
  const r = $(".chart-wrap").getBoundingClientRect();
  tip.innerHTML = t;
  tip.style.left = `${e.clientX - r.left + 14}px`;
  tip.style.top = `${e.clientY - r.top - 10}px`;
  tip.style.opacity = 1;
});
loadBench();

// Reveal sections as they scroll in.
const io = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && e.target.classList.add("in")), { threshold: 0.12 });
document.querySelectorAll(".section, .card").forEach((el) => io.observe(el));
