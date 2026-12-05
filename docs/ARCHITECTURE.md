# Architecture

This document describes the full design of `hnsw-vector-engine` (C++20): the components, how a request moves through them, the main classes and functions of each module, the HTTP middleware chain, the on-disk format and the concurrency model.

---

## 1. High-level view

```
                    ┌──────────────────────────────────────────────┐
  HTTP client ───▶  │ server (cpp-httplib + own middleware chain)  │
                    │  request-id → logging → metrics → recover    │
                    │  → timeout → body-limit → auth → rate-limit  │
                    │  → concurrency-limit → router → handlers     │
                    └───────────────────────┬──────────────────────┘
                                            │
                    ┌───────────────────────▼──────────────────────┐
                    │ engine                                       │
                    │  CollectionManager → Collection              │
                    │  QueryPlanner  ·  HybridSearcher (RRF)       │
                    └──┬──────────┬───────────┬──────────┬─────────┘
                       │          │           │          │
              ┌────────▼──┐ ┌─────▼─────┐ ┌───▼─────┐ ┌──▼───────┐
              │ hnsw      │ │ textindex │ │ filter  │ │ storage  │
              │ graph     │ │ BM25      │ │ metadata│ │ WAL +    │
              │ index     │ │ inverted  │ │ store + │ │ snapshot │
              │           │ │ index     │ │ bitmaps │ │ recovery │
              └─────┬─────┘ └───────────┘ └─────────┘ └──────────┘
                    │
              ┌─────▼─────┐
              │ vecore    │  distance functions (scalar + AVX2)
              └───────────┘
```

Each box is a static library in CMake (`hve_vecore`, `hve_hnsw`, …). Only `server` knows about HTTP.

**Design rules**

- Every write goes to the WAL first, then into memory. The client gets an answer only after that.
- Reads never wait for disk. The index lives in memory; disk is for durability.
- Internal ids are dense `uint32_t` (`hve::Id`), so hot paths use arrays instead of hash maps. User ids (strings) are mapped to internal ids in one place.
- Errors inside libraries are exceptions derived from `hve::Error`; the server turns them into HTTP status codes.

---

## 2. `vecore`: vectors and distance

```cpp
namespace hve {
using Id = std::uint32_t;
enum class Metric { L2, Cosine, Dot };
using DistanceFn = float (*)(const float* a, const float* b, std::size_t dim);
}
```

| Function | Purpose |
|---|---|
| `float l2_sq(const float*, const float*, size_t)` | Squared Euclidean distance (no square root; ordering is the same). |
| `float dot(const float*, const float*, size_t)` | Inner product. |
| `float dot_distance(a, b, dim)` | `-dot(a, b)`, so smaller is better for every metric. |
| `float cosine_distance(a, b, dim)` | `1 - dot(a, b)`; valid because cosine vectors are normalised when stored and when queried. |
| `void normalize(float* v, size_t dim)` | Scales to unit length. |
| `DistanceFn distance_fn(Metric)` | Picks the function once per index (best SIMD level available), so the hot loop has no branch. |
| `detail::l2_sq_avx2`, `detail::dot_avx2` | AVX2 + FMA, 8 floats per step with two accumulators. Built in a separate file compiled with `/arch:AVX2` (MSVC) or `-mavx2 -mfma` (GCC/Clang). |
| `bool cpu_has_avx2_fma()` | Runtime check with `cpuid` + `xgetbv` (checks the OS saves AVX registers). |
| `SimdLevel active_simd()` | Reports what was chosen (shown in stats and logs). |

Tests: AVX2 and scalar results agree within a relative `1e-4` on random inputs of many lengths, including odd tails (randomised tests in GoogleTest).

---

## 3. `hnsw`: the graph index

### Background

HNSW (Hierarchical Navigable Small World) is a layered graph. Layer 0 holds every node; each higher layer holds a random, shrinking subset. A search starts at the top layer, moves greedily toward the query, drops a layer and repeats. On layer 0 it does a beam search of width `ef`.

### Parameters

```cpp
struct HnswParams {
    std::size_t m = 16;                // max links per node on layers > 0
    std::size_t m0 = 32;               // max links on layer 0
    std::size_t ef_construction = 200; // beam width while inserting
    std::size_t ef_search = 64;        // default beam width while searching
    std::uint64_t seed = 42;           // reproducible level choice
    bool keep_pruned = false;          // fill empty link slots with pruned candidates
    // level factor ml = 1 / ln(m) is derived
};
```

### Data structures

```cpp
class Hnsw {
    struct LayerLinks {
        mutable std::shared_mutex mu;
        std::vector<Id> ids;
    };
    struct Node {
        std::uint8_t level;                       // top layer of this node
        std::atomic<bool> deleted{false};         // tombstone
        std::unique_ptr<LayerLinks[]> links;      // links[0..level]
    };

    std::size_t dim_;
    Metric metric_;
    DistanceFn dist_;
    HnswParams p_;
    double ml_;

    mutable std::shared_mutex grow_mu_;           // shared: insert/search, exclusive: grow
    std::vector<float> vectors_;                  // row i = vectors_[i*dim .. (i+1)*dim]
    std::vector<std::unique_ptr<Node>> nodes_;
    std::atomic<std::uint32_t> count_{0};

    std::mutex entry_mu_;
    std::atomic<std::int64_t> entry_{-1};         // packs (id, level); -1 = empty
    std::mutex rng_mu_;
    std::mt19937_64 rng_;
};
```

Storage grows by doubling. Growth takes `grow_mu_` exclusively, so no reader ever sees a moved buffer; normal inserts and searches only take it shared.

### Functions

| Function | What it does |
|---|---|
| `Hnsw(dim, metric, params, initial_capacity)` | Creates an empty index. |
| `int random_level()` | `floor(-ln(U(0,1)) * ml)`, capped at 16. About 1/m of the nodes reach each higher layer. |
| `Id insert(std::span<const float> v)` | 1. check dimension, normalise for cosine. 2. take an id, grow if needed, copy the vector, create the node. 3. greedy search (ef = 1) from the entry point down to layer `L+1`. 4. for each layer `min(L, top)..0`: `search_layer` with `ef_construction`, `select_neighbors` keeps `m`, set own links, `add_link` on each neighbour. 5. if `L` is above the top, become the entry point. |
| `std::vector<Hit> search(query, k, ef = 0, const Filter* filter = nullptr)` | Greedy descent through upper layers, then `search_layer` on layer 0 with `max(ef, k)`. Tombstoned and filtered-out nodes are **walked through** (keeps the graph connected) but never **returned**. |
| `search_layer(q, entries, ef, layer, accept)` | Core beam search: min-heap of candidates, max-heap of the best `ef` accepted results, generation-stamped visited set. Stops when the next candidate is farther than the worst result and results are full. |
| `select_neighbors(candidates, m)` | Heuristic from the HNSW paper (Alg. 4): keep a candidate only if it is closer to the new node than to every neighbour already kept. Spreads links in different directions; much better recall on clustered data. |
| `add_link(node, new_id, layer)` | Adds a back-link. If the list is full (`m` or `m0`), re-runs `select_neighbors` over the old list plus the new id. Locks only that one list. |
| `bool mark_deleted(Id)` | Sets the tombstone. |
| `std::vector<Hit> brute_force(query, k, filter)` | Exact search, used for recall tests and by the query planner for tiny filtered sets. |
| `size()`, `deleted_count()`, `memory_bytes()`, `check_invariants()` | Stats and debug checks. |
| `save(std::ostream&)`, `static load(std::istream&)` | Snapshot read/write (Part 2). |
| `compact()` | Rebuild without tombstones when > 20% deleted (not built yet; snapshots + replay keep tombstones). |

### Visited set

`thread_local` vector of `uint32_t` stamps. Marking = `stamp[id] = gen`; a new search = `++gen`. When the index outgrows the array it is resized; when `gen` wraps to 0 the array is zeroed once. No clearing per query.

### Filtered search

Filtering happens during the walk, not after, so the result count stays right. When a filter is very selective the walk wanders for long, so the query planner (section 6) switches to brute force over the matching ids instead.

### Correctness tests

- Recall@10 ≥ 0.95 against brute force on 10k random vectors with `ef = 64`.
- Link lists never exceed `m` / `m0`; no self links; every id is valid.
- 8 threads inserting at once keep recall the same as one thread.
- Deleted and filtered-out ids are never returned.

---

## 4. `textindex`: BM25 keyword search

*Built in Part 3.* Files: `include/hve/textindex/`, `src/textindex/`.

### Tokenizer

`tokenize(text, opts)`: split → lowercase → drop stop words → drop by length → stem.

- A word is a run of ASCII letters/digits **or any non-ASCII byte**, so UTF-8 words (`café`, `東京`) stay whole; they are not lowercased or stemmed.
- ~130 English stop words; tokens longer than 64 bytes are dropped.
- `porter_stem(word)`: the full Porter (1980) algorithm (steps 1a–5), written from the reference implementation and tested against the paper's vocabulary. Only plain `a-z` words are stemmed.

### Inverted index

```cpp
struct Posting { Id doc; uint32_t tf; };
class InvertedIndex {
    unordered_map<string, uint32_t> vocab_;     // term -> term id
    vector<vector<Posting>> postings_;          // term id -> postings sorted by doc id
    vector<uint32_t> df_;                       // live docs per term
    vector<DocInfo> docs_;                      // per id: length, live flag, distinct term ids
    uint64_t total_len_; size_t doc_count_;     // live docs only
};
```

```
score(D, Q) = Σ_t∈Q  idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|D|/avgdl))      k1 = 1.2, b = 0.75
idf(t)      = ln(1 + (N − df + 0.5) / (df + 0.5))                                  never negative
```

| Function | What it does |
|---|---|
| `add_document(id, text)` | Counts term frequencies, appends postings (insert in order if ids arrive out of order), updates df, length totals. |
| `remove_document(id)` | Marks dead and **updates df, N and avgdl right away** (each doc remembers its distinct terms), so scores equal an index that never had the doc. Postings stay until `compact()`. |
| `search(query, k, filter)` | Term-at-a-time into an accumulator, skip dead/filtered docs, partial sort; ties → smaller id. Repeated query terms count again. |
| `score(query, id)`, `idf(term)` | For tests and debugging. |
| `compact()` | Drops postings of removed docs; results unchanged. |
| `save` / `load` | Binary: params, vocab, live postings, doc lengths; df and totals rebuilt on load. |

Not internally synchronised: the collection wraps it in a `shared_mutex`. Later: WAND / block-max pruning for long posting lists.

---

## 5. `filter`: metadata filtering

*Built in Part 3.* Files: `include/hve/filter/`, `src/filter/`.

### Filter language (Mongo style)

```json
{"lang": "en", "year": {"$gte": 2020, "$lt": 2025}, "$or": [{"tags": "rust"}, {"tags": "go"}]}
```

- Field operators: `$eq $ne $gt $gte $lt $lte $in $nin $exists`. A plain value means `$eq`. Several operators on one field, or several keys, mean AND.
- Logic: `$and`, `$or` (non-empty arrays), `$not` (object). `{}` matches everything.
- Array fields mean "contains": `{"tags": "rust"}` matches `"tags": ["rust", "db"]`.
- `$ne` / `$nin` also match documents without the field. Ranges take numbers only; numbers compare as doubles (`2020 == 2020.0`); strings, numbers and booleans never equal each other.
- `parse_filter` throws `FilterError` (→ HTTP 400) naming the operator and field, e.g. `$gt needs a number (field "year")`. Nesting is limited to 32 levels.
- Metadata must be a flat object of strings, numbers, booleans or arrays of those (`validate_metadata`).

### `MetadataStore`

| Index | Structure | Serves |
|---|---|---|
| keyword | `(field, type, value) → Roaring bitmap` | `$eq`/`$in` on strings and booleans |
| numeric | `field → std::map<double, Roaring>` | `$eq`/`$in` on numbers, ranges (range scan + `fastunion`) |
| exists | `field → Roaring` | `$exists` |
| all | `Roaring` of live ids | `$ne`, `$nin`, `$not`, `{}` |

| Function | What it does |
|---|---|
| `set(id, meta)` | Validates first (nothing changes on error), removes the old entry, indexes every value (each array element). |
| `remove(id)`, `get(id)` | |
| `evaluate(expr) → Roaring` | AND = intersect (stops early when empty), OR = union, NOT / `$ne` / `$nin` = all minus. |
| `selectivity(expr)` | matching / live, for the query planner. |
| `as_filter(expr)` | Computes the bitmap once and returns a `bool(Id)` callback for `Hnsw::search` / `InvertedIndex::search`. |
| `save` / `load` | JSON per id; indexes rebuilt on load. |
| `matches(meta, expr)` | Direct evaluation of one document, the reference the index is tested against. |

### Tests (Part 3)

- Tokenizer and the Porter paper vocabulary (~80 words).
- BM25 equals a formula-by-formula reference on a random corpus (scores and top-10), obvious-winner ranking, rare terms weigh more, long docs penalised, **remove == never added**, compaction, re-adding an id, out-of-order ids, filter, save/load.
- Every filter operator and boundary, `$ne` with missing fields, nesting, ~15 bad filters with their messages, bad metadata leaves the store unchanged, replace/remove, selectivity, **indexed evaluation == direct evaluation** on 2000 random docs with updates and deletes, filtered HNSW recall ≥ 0.95, save/load.

---
## 6. `engine`: collections, hybrid search, query planner

```cpp
class Collection {
    std::string name_;
    CollectionConfig cfg_;            // dim, metric, hnsw params, text fields
    IdMap ids_;                       // string <-> Id
    Hnsw hnsw_;
    InvertedIndex text_;   std::shared_mutex text_mu_;
    MetadataStore meta_;   std::shared_mutex meta_mu_;
    Wal wal_;
};
```

| Function | What it does |
|---|---|
| `CollectionManager::open(data_dir)` | Loads each collection: snapshot, then WAL replay. |
| `create(name, cfg)`, `get(name)`, `drop(name)` | Map guarded by `std::shared_mutex`. |
| `Collection::upsert(docs)` | Validate, write **one WAL record per batch** and sync it, then: tombstone the old id if the user id exists, take a new id, update `IdMap`, insert into HNSW (thread pool), BM25 and metadata. Ids are assigned in WAL order so replay gives the same ids. |
| `remove(ids)` | WAL first, then tombstone everywhere. |
| `get(id)` | Vector + metadata. |
| `search(req)` | Runs the planner below. |
| `snapshot()` | Section 7. |

### Query planner

```
plan(req, filter_bits):
    sel = matching / total
    no vector                       → KeywordOnly
    sel == 0                        → Empty
    matching <= 10000 or sel < 0.01 → BruteForce over matching ids (tuned from benchmarks)
    else                            → HnswFiltered, ef = min(max(ef, k / sel), 1000)
    text present                    → also BM25, then fuse
```

### Hybrid search

| Function | What it does |
|---|---|
| `hybrid_search(req)` | Vector and BM25 searches in parallel (thread pool), `k * 4` candidates each, then fuse. |
| `rrf(lists, k = 60)` | `score(d) = Σ 1 / (k + rank_i(d))`. Uses only ranks, so score scales don't matter. |
| `weighted(vec, bm25, alpha)` | Min-max normalise each list, then `alpha * vec + (1 - alpha) * bm25`. |

---

## 7. `storage`: WAL, snapshots and recovery

*Built in Part 2.* Files: `include/hve/storage/`, `src/storage/`.

```
<index dir>/
├── index.conf                          dim, metric, HNSW parameters (written atomically)
├── snapshot-00000000000000000300/      graph.bin · MANIFEST
├── snapshot-00000000000000000500/      newest; the older one is the fallback
└── wal/00000000000000000301.log, …/00000000000000000501.log (active)
```

Later parts add `text.bin` and `meta.bin` to each snapshot for BM25 and metadata.

### Building blocks

| Piece | What it does |
|---|---|
| `AppendFile` | Append-only file on a raw OS handle (`open`/`write`/`fsync`, `_wopen`/`_write`/`_commit` on Windows). No user-space buffer, so once `write_all()` returns the bytes survive a process crash; `sync()` makes them survive power loss. |
| `sync_path`, `sync_dir`, `write_file_atomic` | Flush a file; flush a directory so creates/renames are durable (POSIX; NTFS journals them itself); temp-file + sync + rename. |
| `crc32c` | CRC-32C, slicing-by-8, chainable. |

### WAL record

```
┌─────────┬─────────┬──────────┬─────────┬─────────────────┐
│ len u32 │ crc u32 │ lsn u64  │ type u8 │ payload         │
└─────────┴─────────┴──────────┴─────────┴─────────────────┘
type: 1 Upsert(batch) · 2 Delete(ids) · 3 CreateCollection · 4 DropCollection
```

`crc` covers `lsn + type + payload`. LSNs start at 1 and have no gaps. Segment files are named after their first LSN.

| Function | What it does |
|---|---|
| `Wal::open(dir, opts)` | Reads every segment in order, checks checksums and that LSNs are consecutive. A cut-off or bad record at the end of the **last** segment is a torn write: the file is cut back to the last good record. The same in an **older** segment throws `CorruptionError`. Returns the records to replay. |
| `Lsn write(type, payload)` | Encodes and writes one record (in the OS, not yet on disk). |
| `wait_durable(lsn)` | Group commit: waits up to `group_commit_window` (1 ms) for another writer's fsync to cover it, otherwise fsyncs itself, covering everyone written so far. |
| `append` | `write` + `wait_durable`. |
| `SyncPolicy` | `Always` (fsync per record), `GroupCommit` (default), `Never` (OS only). |
| `rotate()`, `truncate_through(lsn)` | New segment at 64 MB; delete segments whose records are all ≤ lsn. |
| `advance_to(lsn)` | After loading a snapshot newer than the log (e.g. the WAL was lost), continue numbering after it. |

A failed write puts the WAL in a failed state; it must be reopened (recovery then cuts off any half-written record).

### Snapshots

| Function | What it does |
|---|---|
| `write_snapshot(root, lsn, parts)` | Writes each part into `snapshot-tmp-<lsn>/`, syncs each file, writes `MANIFEST` (size + CRC-32C per file, then `end`), syncs the folder, renames it to `snapshot-<lsn>/` (the commit point), syncs the parent. |
| `verify_snapshot` | Header, LSN, every file's size and checksum, and the `end` line. |
| `latest_valid_snapshot` | Newest snapshot that verifies; damaged ones are skipped and reported. |
| `prune_snapshots(keep)`, `remove_temp_snapshots` | Keep the newest N; delete half-written temp folders. |
| `Hnsw::save` / `Hnsw::load` | Binary graph format including the RNG state, so a loaded index continues exactly like the original. `load` validates every id, level and link count. |

### `DurableHnsw`: putting it together

```
insert_batch(vecs):
    shared lock (snapshot waits for in-flight writes)
    lock order_mu:  first = hnsw.reserve(n);  lsn = wal.write(Upsert{first, n, vectors})
    wal.wait_durable(lsn)                      ← the write is now durable
    hnsw.insert_reserved(first + i, vec_i)     ← then it goes into memory
    return ids
```

Ids are reserved under the same lock that orders WAL records, so **id order = LSN order** and replay recreates the same id → vector mapping. If a WAL write fails, the index stops accepting writes (reserved ids could never be filled).

`snapshot()`: exclusive lock (writers pause, searches continue) → save graph at `last_lsn` → rotate WAL → prune to the newest 2 snapshots → delete WAL segments covered by the **older** kept snapshot, so falling back to it still has the WAL it needs.

`open()`: read `index.conf` (stored params win; dim/metric must match) → remove temp snapshots → load newest valid snapshot (or start empty) → open WAL (repairs a torn tail) → refuse if records between the snapshot and the WAL are missing → replay records after the snapshot. `recovery()` reports what happened.

### Tests

- WAL: replay, binary payloads, torn tail cut and log continues, bad checksum on the last record, corruption in an older segment, rotation + truncation, `advance_to`, 8 concurrent writers under each `SyncPolicy` (unique, gap-free LSNs).
- Snapshots: save/load round trip, loaded index continues identically, truncated/garbage data rejected, damaged newest snapshot falls back, truncated MANIFEST, temp folders, pruning.
- Durable: restart replays WAL, deletes survive, snapshot + WAL tail, WAL trimming, damaged snapshot → older snapshot + longer replay, torn WAL tail, snapshot with the WAL deleted, config mismatch, concurrent writers with a snapshot in the middle.
- **SIGKILL (Linux):** a child process inserts and reports each acknowledged id; the parent kills it with `SIGKILL` mid-stream, reopens, and checks every acknowledged id holds the right vector.

---

## 8. `server`: HTTP API and middleware

Transport: **cpp-httplib** (thread pool, keep-alive). It only converts requests: `HttpServer` turns an `httplib::Request` into a plain `HttpRequest`, calls `App::handle`, and copies the `HttpResponse` back. Everything else is in the project's own middleware chain, which tests drive directly without sockets.

```cpp
struct Context {
    HttpRequest& req;  HttpResponse& res;
    std::string request_id;
    std::string route;            // route pattern, the metrics label
    Role required;                // role the route needs (None = public)
    bool heavy, write;            // concurrency limit / write rate budget
    std::map<std::string, std::string> params;   // {name}, {id}
    Role role;  std::string principal;           // set by Auth (key name, never the key)
    Clock::time_point start;  std::optional<Clock::time_point> deadline;
};
using Next = std::function<void()>;
using Middleware = std::function<void(Context&, const Next&)>;
class Pipeline { void add(Middleware); void run(Context&, const Handler&) const; };
```

The router matches the route **before** the chain runs, so Auth and RateLimit know which role and budget apply. Unknown paths still go through the whole chain (they need a key, then get 404/405).

### Middleware chain (outermost first)

| # | Middleware | Purpose | Result on failure |
|---|---|---|---|
| 1 | `RequestId` | Keeps a sane client `X-Request-Id` (≤128 chars of `[A-Za-z0-9-_.]`), otherwise makes a UUIDv7; echoes it back. | |
| 2 | `AccessLog` | One JSON line per request: ts, request id, method, path, route, status, ms, principal, remote. | |
| 3 | `Metrics` | `hve_http_requests_total{method,route,status}`, `hve_http_request_duration_seconds{route}` histogram, in-flight gauge, points and last LSN per collection. | |
| 4 | `Cors` | Only when `cors_origins` is set. Answers preflight with 204; adds headers to errors too (it sits outside Recover). | |
| 5 | `Recover` | `HttpError` → its status; `BadRequest`/`FilterError`/bad JSON → 400; `NotFound` 404; `Conflict` 409; `Timeout` 408; anything else → 500 with no details (details go to the log). | 4xx / 500 |
| 6 | `BodyLimit` | Body or `Content-Length` over `max_body_bytes` (32 MB). | 413 |
| 7 | `Auth` | `Authorization: Bearer <key>`; keys stored as SHA-256 (own implementation), every key compared in constant time. Roles `read` < `write` < `admin`. Public routes (`/health`) skip it. No keys configured → auth off. | 401 / 403 |
| 8 | `RateLimit` | Token bucket per key, separate read/write budgets, burst = 1 s worth. | 429 + `Retry-After` |
| 9 | `Timeout` | Sets the deadline (`request_timeout_ms`, or a smaller `timeout_ms` from the search body). Search checks it between steps. | 408 |
| 10 | `ConcurrencyLimit` | Caps in-flight heavy requests (search, upsert, snapshot). | 503 + `Retry-After` |

### Routes

| Route | Role | Heavy |
|---|---|---|
| `GET /health` | public | |
| `GET /metrics` | read | |
| `POST /v1/collections` · `GET /v1/collections` | write · read | |
| `GET /v1/collections/{name}` · `DELETE …/{name}` | read · admin | |
| `POST /v1/collections/{name}/points` | write | ✓ |
| `GET /v1/collections/{name}/points/{id}` | read | |
| `POST /v1/collections/{name}/points/delete` | write | |
| `POST /v1/collections/{name}/search` | read | ✓ |
| `POST /v1/collections/{name}/snapshot` | admin | ✓ |

Request/response shapes: [API.md](API.md).

### Errors

Engine errors (`hve/engine/errors.hpp`): `BadRequest` (an `invalid_argument`), `NotFound`, `Conflict`, `Timeout`. The server adds `HttpError{status, code, headers}` for its own failures (401, 403, 405, 413, 429, 503). Body: `{"error": {"code": "bad_request", "message": "...", "request_id": "..."}}`.

### Config

A JSON file (`--config server.json`) overridden by env vars. JSON instead of TOML keeps the dependency list short (nlohmann/json is already there).

```json
{
  "bind": "0.0.0.0:8080", "threads": 8, "data_dir": "./data",
  "request_timeout_ms": 10000, "max_body_bytes": 33554432,
  "wal_sync": "group_commit", "group_commit_us": 1000, "snapshot_every_ops": 100000,
  "read_rps": 500, "write_rps": 50, "max_inflight_heavy": 64,
  "cors_origins": ["https://app.example"],
  "api_keys": [{"name": "ci", "sha256": "<sha256 of the key>", "role": "read"}]
}
```

Env: `HVE_BIND`, `HVE_DATA_DIR`, `HVE_THREADS`, `HVE_API_KEY` (plain key, admin role, ≥16 chars), `HVE_READ_RPS`, `HVE_WRITE_RPS`, `HVE_WAL_SYNC`, `HVE_SNAPSHOT_EVERY_OPS`, `HVE_LOG_REQUESTS`.

### Graceful shutdown

SIGINT/SIGTERM: stop accepting, let in-flight requests finish, snapshot every collection (so the next start skips WAL replay), exit. Logging is a small JSON-lines writer to stdout instead of spdlog. Response compression is left to a reverse proxy, as is TLS.

---

## 9. Concurrency model

| Structure | Lock | Why |
|---|---|---|
| `CollectionManager` map | `std::shared_mutex` | Rare writes. |
| HNSW storage (vectors, nodes) | `grow_mu_` shared for insert/search, exclusive only to grow | No reader ever sees a moved buffer. |
| HNSW link lists | one `std::shared_mutex` per node per layer | Inserts lock only what they touch. |
| HNSW entry point | `std::atomic` + mutex for updates | Read on every search, changed rarely. |
| Tombstones | `std::atomic<bool>` per node | Lock-free check during search. |
| BM25, metadata | `std::shared_mutex` | Simple first; shard later if needed. |
| WAL | mutex + group-commit condition variable | Keeps records in order. |

Lock order: manager → collection → WAL → indexes. Inside HNSW a thread holds at most **one** link-list lock at a time (copy the list, then unlock), so it cannot deadlock.

Sanitizers: the CI runs the tests under ThreadSanitizer and AddressSanitizer (Linux/Clang).

---

## 10. Benchmarks

Against **FAISS `IndexHNSWFlat`** (same `M`, `ef`) and **pgvector** (HNSW) on SIFT1M (L2) and GloVe-100 (cosine): recall@10, QPS (1 thread / all threads), p50/p99, build time, memory, recall-vs-QPS curve over `ef_search` 16…512. See [BENCHMARKS.md](BENCHMARKS.md).

---

## 11. Tech choices

| Need | Library |
|---|---|
| Language / build | C++20, CMake ≥ 3.24, MSVC / GCC / Clang |
| HTTP server | cpp-httplib |
| JSON | nlohmann/json 3.11 |
| Bitmaps | CRoaring 4.2 |
| Logging | own JSON-lines writer (stdout) |
| Config | JSON file + `HVE_*` env vars |
| Checksums | CRC-32C (own, table-based) |
| Tests | GoogleTest |
| Micro-benchmarks | Google Benchmark |
| Dependencies | CMake `FetchContent`, pinned versions |