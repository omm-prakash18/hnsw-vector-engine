# HTTP API

Base URL: `http://localhost:8080`. All bodies are JSON. Every endpoint except `/health` needs `Authorization: Bearer <api-key>` (unless the server runs with no keys configured). Every response carries `X-Request-Id`.

## Collections

### Create

`POST /v1/collections`

```json
{
  "name": "articles",
  "dim": 384,
  "metric": "cosine",
  "hnsw": { "m": 16, "ef_construction": 200, "ef_search": 64 },
  "text_fields": ["title", "body"]
}
```

`201 Created` → `{"name": "articles", "dim": 384, "metric": "cosine"}`
`409` if the name already exists.

### List / get / drop

- `GET /v1/collections` → `{"collections": [{"name": "articles", "count": 10234}]}`
- `GET /v1/collections/articles` → config + stats (`count`, `deleted`, `memory_bytes`, `last_snapshot_lsn`)
- `DELETE /v1/collections/articles` → `204`

## Points

### Upsert

`POST /v1/collections/articles/points`

```json
{
  "points": [
    {
      "id": "doc-1",
      "vector": [0.12, -0.03, ...],
      "text": { "title": "Intro to HNSW", "body": "Graphs for nearest neighbour search..." },
      "metadata": { "lang": "en", "year": 2024, "tags": ["ann", "graphs"] }
    }
  ]
}
```

`200` → `{"upserted": 1, "lsn": 1043}`. The response is sent after the WAL record is synced.
`400` if a vector has the wrong length.

### Get

`GET /v1/collections/articles/points/doc-1?with_vector=false`

### Delete

`POST /v1/collections/articles/points/delete` → body `{"ids": ["doc-1", "doc-2"]}` → `{"deleted": 2}`

## Search

`POST /v1/collections/articles/search`

```json
{
  "vector": [0.11, -0.02, ...],
  "text": "hnsw graph recall",
  "k": 10,
  "ef": 128,
  "filter": { "lang": "en", "year": { "$gte": 2020 } },
  "fusion": { "type": "rrf", "k": 60 },
  "with_metadata": true,
  "with_vector": false,
  "timeout_ms": 200
}
```

- Only `vector` → vector search. Only `text` → BM25. Both → hybrid.
- `fusion` can also be `{"type": "weighted", "alpha": 0.7}`.
- Filter operators: `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$and`, `$or`, `$not`. A plain value means `$eq`.

Response:

```json
{
  "hits": [
    { "id": "doc-1", "score": 0.0328, "metadata": { "lang": "en", "year": 2024 } }
  ],
  "plan": "hnsw_filtered+bm25+rrf",
  "took_ms": 3.4
}
```

`plan` tells you which path the query planner chose, which helps when debugging.

## Operations

- `POST /v1/collections/articles/snapshot` (admin key) → `{"lsn": 1043}`
- `GET /health` → `{"status": "ok"}`
- `GET /metrics` → Prometheus text format

## Errors

```json
{ "error": { "code": "bad_request", "message": "vector has 512 dims, collection expects 384", "request_id": "0192f3..." } }
```

| Status | Code |
|---|---|
| 400 | `bad_request` |
| 401 | `unauthorized` |
| 403 | `forbidden` |
| 404 | `not_found` |
| 405 | `method_not_allowed` |
| 408 | `timeout` |
| 409 | `conflict` |
| 413 | `payload_too_large` |
| 429 | `rate_limited` |
| 500 | `internal` |
| 503 | `overloaded` |
