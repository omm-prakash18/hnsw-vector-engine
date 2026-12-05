// A small HNSW (Malkov & Yashunin) in plain JS, the same algorithm as src/hnsw/hnsw.cpp,
// used only to drive the hero animation. 2-D points, squared L2 distance.

export class MiniHnsw {
  constructor({ m = 5, efConstruction = 32, seed = 7 } = {}) {
    this.m = m;
    this.m0 = 2 * m;
    this.efc = efConstruction;
    this.ml = 1 / Math.log(m);
    this.pts = [];
    this.levels = [];
    this.links = []; // links[id][layer] = [ids]
    this.entry = -1;
    this.maxLevel = -1;
    this.rand = mulberry32(seed);
  }

  dist(a, b) {
    const dx = a[0] - b[0], dy = a[1] - b[1];
    return dx * dx + dy * dy;
  }

  // Greedy walk on one layer: always move to the closest neighbour. Returns the path.
  greedy(q, start, layer) {
    let cur = start, curD = this.dist(q, this.pts[cur]);
    const path = [cur];
    for (let moved = true; moved; ) {
      moved = false;
      for (const n of this.links[cur][layer]) {
        const d = this.dist(q, this.pts[n]);
        if (d < curD) { cur = n; curD = d; moved = true; }
      }
      if (moved) path.push(cur);
    }
    return path;
  }

  // Beam search on one layer (ef candidates). Returns [{id, d}] sorted, plus visit order.
  searchLayer(q, entries, ef, layer) {
    const seen = new Set(entries);
    let cand = entries.map((id) => ({ id, d: this.dist(q, this.pts[id]) }));
    let best = [...cand];
    const visited = [];
    while (cand.length) {
      cand.sort((a, b) => a.d - b.d);
      const c = cand.shift();
      best.sort((a, b) => a.d - b.d);
      if (best.length >= ef && c.d > best[best.length - 1].d) break;
      visited.push(c.id);
      for (const n of this.links[c.id][layer]) {
        if (seen.has(n)) continue;
        seen.add(n);
        const d = this.dist(q, this.pts[n]);
        if (best.length < ef || d < best[best.length - 1].d) {
          cand.push({ id: n, d });
          best.push({ id: n, d });
          best.sort((a, b) => a.d - b.d);
          if (best.length > ef) best.pop();
        }
      }
    }
    return { best: best.sort((a, b) => a.d - b.d), visited };
  }

  // Keeps a candidate only if it is closer to the new node than to any kept one, so links
  // point in different directions (the paper's heuristic).
  select(base, cands, m) {
    const out = [];
    for (const c of cands) {
      if (out.length >= m) break;
      if (out.every((o) => this.dist(this.pts[c.id], this.pts[o.id]) > c.d)) out.push(c);
    }
    for (const c of cands) if (out.length < m && !out.includes(c)) out.push(c);
    return out;
  }

  insert(p) {
    const id = this.pts.length;
    const level = Math.min(3, Math.floor(-Math.log(1 - this.rand()) * this.ml));
    this.pts.push(p);
    this.levels.push(level);
    this.links.push(Array.from({ length: level + 1 }, () => []));
    if (this.entry < 0) { this.entry = id; this.maxLevel = level; return id; }

    let cur = this.entry;
    for (let l = this.maxLevel; l > level; l--) cur = this.greedy(p, cur, l).at(-1);
    let entries = [cur];
    for (let l = Math.min(level, this.maxLevel); l >= 0; l--) {
      const { best } = this.searchLayer(p, entries, this.efc, l);
      const maxM = l === 0 ? this.m0 : this.m;
      const chosen = this.select(p, best, this.m);
      this.links[id][l] = chosen.map((c) => c.id);
      for (const c of chosen) {
        const nl = this.links[c.id][l];
        nl.push(id);
        if (nl.length > maxM) {
          const sorted = nl.map((n) => ({ id: n, d: this.dist(this.pts[c.id], this.pts[n]) })).sort((a, b) => a.d - b.d);
          this.links[c.id][l] = this.select(this.pts[c.id], sorted, maxM).map((x) => x.id);
        }
      }
      entries = best.map((b) => b.id);
    }
    if (level > this.maxLevel) { this.maxLevel = level; this.entry = id; }
    return id;
  }

  // Full search, recording every step for the animation:
  // [{layer, path:[ids]}...] for the upper layers, then the layer-0 beam and the top k.
  trace(q, k = 5, ef = 24) {
    const steps = [];
    let cur = this.entry;
    for (let l = this.maxLevel; l > 0; l--) {
      const path = this.greedy(q, cur, l);
      steps.push({ layer: l, path });
      cur = path.at(-1);
    }
    const { best, visited } = this.searchLayer(q, [cur], ef, 0);
    steps.push({ layer: 0, path: [cur], visited });
    return { steps, results: best.slice(0, k).map((b) => b.id) };
  }
}

export function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
