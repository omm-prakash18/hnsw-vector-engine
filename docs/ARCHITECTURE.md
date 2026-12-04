# Architecture

This document describes the full design of `hnsw-vector-engine`: the components, how a request moves through them, the main functions of each module, the HTTP middleware stack, the on-disk format and the concurrency model.

---

## 1. High-level view

```
                    ┌──────────────────────────────────────────────┐
  HTTP client ───▶  │ server (axum)                                │
                    │  middleware: request-id → tracing → metrics  │
                    │  → timeout → body-limit → auth → rate-limit  │
                    │  → handlers                                  │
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
              │ vecore    │  distance functions (scalar + SIMD)
              └───────────┘
```

**Rules for the design**

- Each crate does one job and has no HTTP code. Only `server` knows about HTTP.
- Every write goes to the WAL first, then into memory. The client gets an answer only after that.
- Reads never wait for disk. The whole index lives in memory; disk is used for durability.
- Internal ids are dense `u32` values (`InternalId`) so arrays can be used instead of hash maps on hot paths. User ids (strings) are mapped to internal ids in one place.

---

## 2. Crate `vecore`: vectors and distance

### Types

```rust
pub type InternalId = u32;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Metric { L2, Cosine, Dot }

/// All vectors of a collection, stored in fixed-size chunks (e.g. 64k rows each).
/// Row i lives in chunks[i / CHUNK][(i % CHUNK) * dim ..].
/// Chunks are never moved or freed while the store is alive, so a reader holding
/// a `&[f32]` stays valid even while writers append new rows.
pub struct VectorStore {
    dim: usize,
    chunks: boxcar::Vec<Box<[f32]>>, // append-only, lock-free reads
    len: AtomicU32,                  // rows that are fully written (Release on write, Acquire on read)
}
```

A plain `Vec<f32>` would not work here: when it grows it moves its buffer, which would break readers that are searching at the same time.

### Functions

| Function | Purpose |
|---|---|
| `fn l2_sq(a: &[f32], b: &[f32]) -> f32` | Squared Euclidean distance. No square root, since ordering stays the same. |
| `fn dot(a: &[f32], b: &[f32]) -> f32` | Inner product. |
| `fn cosine_dist(a, b) -> f32` | `1 - dot(a, b)`, valid because vectors are normalised when stored. |
| `fn normalize(v: &mut [f32])` | Scales to unit length; used for `Cosine` on insert and on query. |
| `fn distance_fn(m: Metric) -> fn(&[f32], &[f32]) -> f32` | Picks the function once per collection, so the hot loop has no `match`. |
| `fn simd::l2_sq_avx2(a, b) -> f32` | AVX2 version using 8 lanes and FMA. Chosen at runtime with `is_x86_feature_detected!`. |
| `fn simd::l2_sq_neon(a, b) -> f32` | ARM version. |
| `VectorStore::push(&self, v: &[f32]) -> InternalId` | Appends a row and returns its id. Takes `&self` so inserts can run while searches read. |
| `VectorStore::get(&self, id) -> &[f32]` | Zero-copy slice of one row. |

Tests: SIMD and scalar results must match within `1e-5` on random inputs (property tests with `proptest`).

---

## 3. Crate `hnsw`: the graph index

### Background

HNSW (Hierarchical Navigable Small World) is a layered graph. Layer 0 holds every node. Each higher layer holds a random, shrinking subset. A search starts at the top layer, moves greedily toward the query, then drops one layer and repeats. On layer 0 it does a wider beam search of width `ef`.

### Parameters

```rust
pub struct HnswParams {
    pub m: usize,               // max links per node on layers > 0  (default 16)
    pub m0: usize,              // max links on layer 0               (default 2*m)
    pub ef_construction: usize, // beam width while inserting          (default 200)
    pub ef_search: usize,       // default beam width while searching  (default 64)
    pub ml: f64,                // level factor = 1 / ln(m)
    pub seed: u64,              // makes level choice reproducible
}
```

### Data structures

```rust
pub struct Hnsw {
    params: HnswParams,
    metric: Metric,
    dist: fn(&[f32], &[f32]) -> f32,
    vectors: VectorStore,
    /// One record per node, in an append-only chunked list (same idea as VectorStore),
    /// so `insert(&self)` can add nodes while other threads search.
    nodes: boxcar::Vec<Node>,
    entry_point: RwLock<Option<(InternalId, u8)>>,
    deleted: RwLock<RoaringBitmap>,  // tombstones
    rng: Mutex<StdRng>,
}

pub struct Node {
    level: u8,                                        // top layer of this node
    /// links[l] = neighbours on layer l, for l in 0..=level.
    /// Layer 0 holds up to m0 ids, higher layers up to m.
    links: Box<[RwLock<SmallVec<[InternalId; 32]>>]>,
}
```

Keeping all layers of a node in one place means a node with level 0 (about 94% of nodes when m = 16) costs only one list, and no hash map lookup is needed on upper layers.

### Functions

| Function | What it does |
|---|---|
| `Hnsw::new(dim, metric, params) -> Self` | Creates an empty index. |
| `fn random_level(&self) -> u8` | `floor(-ln(U(0,1)) * ml)`. Gives about 1/m of nodes on each higher layer. |
| `fn insert(&self, id: InternalId, v: &[f32]) -> Result<()>` | 1. pick level `L`. 2. from the entry point, greedy search down to layer `L+1`. 3. for each layer `L..=0`: `search_layer` with `ef_construction`, `select_neighbors_heuristic`, link both ways, `shrink_connections` on neighbours that are over the limit. 4. if `L` is above the current top, this node becomes the new entry point. |
| `fn search(&self, q: &[f32], k, ef, filter: Option<&dyn Fn(InternalId)->bool>) -> Vec<(InternalId, f32)>` | Greedy descent through the upper layers with `ef = 1`, then `search_layer` on layer 0 with `max(ef, k)`. Removes tombstones and filtered-out nodes from the **results**, but still walks through them so the graph stays connected. |
| `fn search_layer(&self, q, entry: &[InternalId], ef, layer, filter) -> BinaryHeap<Candidate>` | Core beam search. Keeps a min-heap of candidates and a max-heap of the best `ef` results, plus a visited set. Stops when the closest candidate is farther than the worst result. |
| `fn select_neighbors_heuristic(&self, q, candidates, m, layer) -> Vec<InternalId>` | Algorithm 4 from the HNSW paper. Keeps a candidate only if it is closer to `q` than to every neighbour already kept. This spreads links in different directions and improves recall on clustered data. Optional `keep_pruned` fills empty slots. |
| `fn shrink_connections(&self, node, layer)` | When a neighbour list goes over `m` (or `m0`), runs the heuristic again on that list. |
| `fn mark_deleted(&self, id)` | Adds the id to the tombstone bitmap. Search skips it in results. |
| `fn compact(&self) -> Hnsw` | Rebuilds the graph without tombstones once more than 20% of nodes are deleted. Runs in a background task. |
| `fn len(&self)`, `fn memory_bytes(&self)` | Stats. |
| `fn to_snapshot(&self, w: impl Write)` / `fn from_snapshot(r: impl Read)` | Writes and reads the graph (see section 7). |

### Visited set

A `Vec<u32>` of generation stamps, reused per thread (`thread_local!`). Marking a node visited means `stamp[id] = gen`. Starting a new query means `gen += 1`. This avoids clearing a large array or a hash set on every query. Two details: the array is resized when the index has grown past it, and when `gen` wraps around to 0 the array is zeroed once so old stamps cannot look current.

### Filtered search

Filtering during the walk (not after it) keeps the result count correct. When the filter is very selective, the graph walk would wander for a long time, so the **query planner** (section 6) switches to brute force over the matching ids instead.

### Correctness tests

- Recall@10 at least 0.95 against brute force on 10k random vectors with `ef = 64`.
- Neighbour lists never exceed `m` / `m0`.
- No node points to itself; links are valid ids.
- Inserting concurrently from 8 threads keeps recall the same as inserting from one.

---

## 4. Crate `textindex`: BM25 keyword search

### Data structures

```rust
pub struct InvertedIndex {
    postings: HashMap<TermId, Vec<Posting>>,   // sorted by doc id
    vocab: HashMap<String, TermId>,
    doc_len: Vec<u32>,                         // indexed by InternalId
    total_len: u64,
    doc_count: u32,
    params: Bm25Params,                        // k1 = 1.2, b = 0.75
}
pub struct Posting { doc: InternalId, tf: u16 }
```

### Functions

| Function | What it does |
|---|---|
| `fn tokenize(text: &str) -> Vec<String>` | Unicode word split, lowercase, stop-word removal, optional Porter stemming (`rust-stemmers`). |
| `fn add_document(&mut self, id, text)` | Counts term frequencies and appends postings. Updates `doc_len`, `total_len`. The collection joins the document's `text_fields` (e.g. title + body) into one string before calling this. |
| `fn remove_document(&mut self, id)` | Marks deleted; postings are cleaned during compaction. |
| `fn idf(&self, term) -> f32` | `ln(1 + (N - df + 0.5) / (df + 0.5))`. |
| `fn score(&self, query_terms, doc) -> f32` | Standard BM25: `Σ idf · tf·(k1+1) / (tf + k1·(1 - b + b·len/avg_len))`. |
| `fn search(&self, query: &str, k, filter) -> Vec<(InternalId, f32)>` | Term-at-a-time scoring into an accumulator, then a top-k heap. Later: WAND pruning for long postings lists. |

---

## 5. Crate `filter`: metadata filtering

### Data model

Each document can carry a flat JSON object of metadata. Supported value types: string, integer, float, bool, and list of strings.

```rust
pub enum FilterExpr {
    Eq(String, Value), Ne(String, Value),
    Gt(String, f64), Gte(String, f64), Lt(String, f64), Lte(String, f64),
    In(String, Vec<Value>),
    And(Vec<FilterExpr>), Or(Vec<FilterExpr>), Not(Box<FilterExpr>),
}
```

JSON form (Mongo style): `{"lang": "en", "year": {"$gte": 2020}, "$or": [{"tag": "rust"}, {"tag": "go"}]}`

### Storage

- **Keyword fields** (string, bool): `HashMap<(field, value), RoaringBitmap>`. `Eq` and `In` become bitmap lookups and unions.
- **Numeric fields**: `BTreeMap<OrderedFloat<f64>, RoaringBitmap>` per field, so range filters are a range scan and a union.
- **Raw metadata**: `Vec<Option<Box<Metadata>>>` by id, returned in results.

### Functions

| Function | What it does |
|---|---|
| `fn parse(json: &serde_json::Value) -> Result<FilterExpr, FilterError>` | Validates operators and types; errors become HTTP 400. |
| `fn index(&mut self, id, meta: &Metadata)` | Adds the id to each matching bitmap. |
| `fn unindex(&mut self, id)` | Removes the id from all bitmaps. |
| `fn evaluate(&self, expr) -> RoaringBitmap` | `And` = intersection, `Or` = union, `Not` = all-ids minus set. |
| `fn selectivity(&self, expr) -> f64` | `matching / total`, used by the query planner. |

---

## 6. Crate `engine`: collections, hybrid search, query planner

### Collection

```rust
pub struct Collection {
    name: String,
    config: CollectionConfig,        // dim, metric, hnsw params, text fields
    ids: IdMap,                      // String <-> InternalId
    hnsw: Hnsw,
    text: RwLock<InvertedIndex>,
    meta: RwLock<MetadataStore>,
    wal: Wal,
    stats: CollectionStats,
}
```

### CollectionManager functions

| Function | What it does |
|---|---|
| `fn open(data_dir) -> Result<Self>` | Loads each collection: snapshot, then WAL replay. |
| `fn create(&self, name, config) -> Result<Arc<Collection>>` | Validates the name, creates its folder, writes `config.json`. |
| `fn get(&self, name) -> Option<Arc<Collection>>` | Read-locked map lookup. |
| `fn drop(&self, name) -> Result<()>` | Removes it from the map, then deletes the folder. |

### Collection functions

| Function | What it does |
|---|---|
| `fn upsert(&self, docs: Vec<Document>) -> Result<UpsertResult>` | Validates the dimension and normalises for cosine. Writes **one WAL record for the whole batch** and fsyncs it. Then for each doc: if the id exists, tombstone the old internal id; assign a new internal id and point the user id at it in `IdMap`; insert into HNSW, BM25 and metadata (HNSW inserts run in parallel with `rayon`). Internal ids are assigned in WAL order, so replaying the WAL gives the same ids. |
| `fn delete(&self, ids: Vec<String>) -> Result<usize>` | WAL first, then tombstone in all three indexes. |
| `fn get(&self, id) -> Option<Document>` | Returns the vector and metadata. |
| `fn search(&self, req: SearchRequest) -> Result<Vec<Hit>>` | Entry point; uses the planner below. |
| `fn snapshot(&self) -> Result<()>` | Writes a snapshot and truncates the WAL (section 7). |

### Query planner

```
fn plan(req, filter_bitmap) -> Plan
    sel = matching / total
    if req has no vector         → KeywordOnly
    if sel == 0                  → Empty
    if matching < 2_000 or sel < 0.01
                                 → BruteForce over the matching ids  (exact, fast when the set is small)
    else                         → HnswFiltered with ef = max(ef, k / sel) capped at 1_000
    if req.text present          → also run BM25 and fuse
```

The thresholds are settings and will be tuned from benchmark results.

### Hybrid search

```rust
pub enum Fusion {
    Rrf { k: u32 },                    // default, k = 60
    Weighted { alpha: f32 },           // alpha * vector + (1 - alpha) * bm25, after min-max normalisation
}
```

| Function | What it does |
|---|---|
| `fn hybrid_search(&self, req) -> Vec<Hit>` | Runs vector and BM25 searches in parallel (`rayon::join`), each for `k * 4` candidates, then fuses. |
| `fn rrf(lists: &[Vec<(InternalId, f32)>], k) -> Vec<(InternalId, f32)>` | `score(d) = Σ 1 / (k + rank_i(d))`. Needs only ranks, so the two score scales do not need to match. |
| `fn weighted(vec, bm25, alpha)` | Min-max normalises each list, then combines. |
| `fn to_hits(&self, scored) -> Vec<Hit>` | Maps internal ids to user ids and attaches metadata and, if asked, the vector. |

---

## 7. Crate `storage`: WAL, snapshots and recovery

### Folder layout

```
data/
└── <collection>/
    ├── config.json
    ├── snapshot-000042/          # latest complete snapshot (written to tmp dir, then renamed)
    │   ├── vectors.bin           # raw f32, little-endian
    │   ├── graph.bin             # levels + neighbour lists
    │   ├── text.bin              # vocab + postings (bincode)
    │   ├── meta.bin              # metadata + id map (bincode)
    │   └── MANIFEST              # lsn, counts, crc32 of each file
    └── wal/
        ├── 000000000043.log
        └── 000000000044.log      # active segment
```

### WAL record format

```
┌─────────┬─────────┬──────────┬─────────┬──────────────────┐
│ len u32 │ crc u32 │ lsn u64  │ type u8 │ payload (bincode) │
└─────────┴─────────┴──────────┴─────────┴──────────────────┘
type: 1 = Upsert(batch)  2 = Delete(ids)  3 = CreateCollection  4 = DropCollection
```

`crc` covers `lsn + type + payload`. A record with a wrong checksum or a cut-off length marks the end of the valid log (a torn write from a crash).

### Functions

| Function | What it does |
|---|---|
| `Wal::open(dir) -> Result<(Wal, Vec<Record>)>` | Opens the segments in order and returns the records to replay. |
| `fn append(&self, rec: &Record) -> Result<Lsn>` | Encodes, writes, then syncs according to `SyncPolicy`. |
| `enum SyncPolicy { Always, GroupCommit { max_delay_ms }, Never }` | `GroupCommit` (default) batches writers that arrive within a few ms into one `fsync`. Writers wait on a channel until their record is synced. |
| `fn rotate(&self)` | Starts a new segment after 64 MB. |
| `fn truncate_before(&self, lsn)` | Deletes segments that a snapshot fully covers. |
| `fn write_snapshot(col, dir) -> Result<Lsn>` | Takes a consistent view (read locks), writes to `snapshot-tmp/`, fsyncs the files and the folder, renames to `snapshot-<lsn>/`, then truncates the WAL. |
| `fn recover(dir) -> Result<Collection>` | Loads the newest snapshot with a valid MANIFEST, then replays WAL records with `lsn > snapshot_lsn`. |

### Crash-safety tests

- Kill the process at random points during upserts (fault-injection test harness); after restart every acknowledged write must be present.
- Corrupt the last bytes of the WAL; recovery must stop cleanly at the last good record.
- Corrupt a snapshot file; recovery must fall back to the previous snapshot plus a longer WAL replay.

---

## 8. Crate `server`: HTTP API and middleware

Built with `axum` + `tokio` + `tower`. Handlers are thin: parse, call `engine`, map errors. CPU-heavy work (search, insert) runs in `tokio::task::spawn_blocking` (or a dedicated `rayon` pool) so it does not block the async runtime.

### Middleware stack (outermost first)

| # | Layer | Purpose | Notes |
|---|---|---|---|
| 1 | `SetRequestIdLayer` / `PropagateRequestIdLayer` | Gives every request an `x-request-id` (UUID v7) and returns it. | From `tower-http`. |
| 2 | `TraceLayer` | Structured logs per request: method, path, status, latency, request id. | `tracing` + JSON output. |
| 3 | `MetricsLayer` (custom) | Prometheus counters and histograms: `http_requests_total{route,status}`, `http_request_duration_seconds{route}`. | Served on `/metrics`. |
| 4 | `CatchPanicLayer` | Turns a panic into a 500 with a JSON body instead of dropping the connection. | |
| 5 | `TimeoutLayer` | Default 10 s; search requests can set a lower `timeout_ms`. | Returns 408. |
| 6 | `RequestBodyLimitLayer` | Default 32 MB, so a huge upsert cannot exhaust memory. | Returns 413. |
| 7 | `CompressionLayer` / `DecompressionLayer` | gzip / zstd for large result sets and upserts. | |
| 8 | `CorsLayer` | Off by default; allow-list from config. | |
| 9 | `AuthLayer` (custom) | Checks `Authorization: Bearer <key>`. Keys stored as SHA-256 hashes, compared in constant time. Roles: `read`, `write`, `admin`. | Skipped for `/health`. Returns 401 / 403. |
| 10 | `RateLimitLayer` (custom) | Token bucket per API key (`governor`). Separate limits for reads and writes. | Returns 429 with `retry-after`. |
| 11 | `ConcurrencyLimitLayer` | Caps in-flight heavy requests so latency stays stable under load. | |

Custom middleware is written as `tower::Layer` + `Service`, or with `axum::middleware::from_fn_with_state` when it is simple:

```rust
async fn auth(
    State(keys): State<Arc<ApiKeys>>,
    mut req: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let token = bearer_token(req.headers()).ok_or(ApiError::Unauthorized)?;
    let role = keys.verify(token).ok_or(ApiError::Unauthorized)?;
    if requires_write(req.method()) && role < Role::Write {
        return Err(ApiError::Forbidden);
    }
    req.extensions_mut().insert(role);
    Ok(next.run(req).await)
}
```

### Handlers

| Handler | Route |
|---|---|
| `create_collection` | `POST /v1/collections` |
| `list_collections` | `GET /v1/collections` |
| `get_collection` | `GET /v1/collections/{name}` |
| `drop_collection` | `DELETE /v1/collections/{name}` |
| `upsert` | `POST /v1/collections/{name}/points` |
| `get_point` | `GET /v1/collections/{name}/points/{id}` |
| `delete_points` | `POST /v1/collections/{name}/points/delete` |
| `search` | `POST /v1/collections/{name}/search` |
| `snapshot` | `POST /v1/collections/{name}/snapshot` (admin) |
| `health` | `GET /health` |
| `metrics` | `GET /metrics` |

Full request and response shapes are in [API.md](API.md).

### Errors

```rust
pub enum ApiError {
    BadRequest(String),        // 400: bad JSON, wrong dimension, bad filter
    Unauthorized, Forbidden,   // 401, 403
    NotFound(String),          // 404
    Conflict(String),          // 409: collection exists
    PayloadTooLarge,           // 413
    TooManyRequests,           // 429
    Internal(anyhow::Error),   // 500: logged with request id, details hidden from the client
}
```

Every error body: `{"error": {"code": "bad_request", "message": "...", "request_id": "..."}}`.

### Config

Loaded from `config.toml`, overridable by env vars (`HVE_` prefix):

```toml
[server]
bind = "0.0.0.0:8080"
request_timeout_ms = 10000
max_body_bytes = 33554432

[storage]
data_dir = "./data"
wal_sync = "group_commit"     # always | group_commit | never
group_commit_ms = 5
snapshot_every_ops = 100000

[limits]
read_rps = 500
write_rps = 50
```

### Graceful shutdown

On SIGTERM / Ctrl-C: stop accepting connections, let in-flight requests finish (up to 30 s), flush and fsync the WAL, then exit. The next start replays the WAL as usual.

---

## 9. Concurrency model

| Structure | Lock | Why |
|---|---|---|
| `CollectionManager.map` | `RwLock<HashMap>` | Rare writes (create/drop). |
| HNSW neighbour lists | One `RwLock` per node | Inserts lock only the nodes they touch, so many inserts and searches run at the same time. |
| HNSW entry point | `RwLock` | Changes rarely. |
| `VectorStore`, HNSW `nodes` | Append-only chunked lists (`boxcar`) + atomic length | Readers never see a moved buffer; a node becomes visible only after its vector and links are written. |
| BM25 index, metadata | `RwLock` | Simple first; can become sharded later. |
| WAL | `Mutex` on the writer + group-commit channel | Keeps records in order. |

Lock order to avoid deadlock: manager → collection → WAL → indexes; inside HNSW, always lock neighbour lists one at a time, never two at once.

---

## 10. Benchmarks

Measured against **FAISS `IndexHNSWFlat`** (same `M` and `ef`) and **pgvector** (HNSW index) on:

- **SIFT1M**: 1M × 128-d, L2
- **GloVe-100**: 1.2M × 100-d, cosine

Reported: recall@10, queries per second (1 thread and all threads), p50/p99 latency, build time, memory. A recall-vs-QPS curve is made by sweeping `ef_search` over 16…512. See [BENCHMARKS.md](BENCHMARKS.md).

---

## 11. Tech choices

| Need | Crate |
|---|---|
| HTTP | `axum`, `tower`, `tower-http`, `tokio` |
| Parallel CPU work | `rayon` |
| Locks | `parking_lot` |
| Append-only concurrent lists | `boxcar` |
| Small inline lists | `smallvec` |
| Bitmaps | `roaring` |
| Serialisation | `serde`, `serde_json`, `bincode` |
| Checksums | `crc32fast` |
| Logs / metrics | `tracing`, `tracing-subscriber`, `metrics`, `metrics-exporter-prometheus` |
| Rate limiting | `governor` |
| Testing | `proptest`, `criterion` (micro-benchmarks) |
