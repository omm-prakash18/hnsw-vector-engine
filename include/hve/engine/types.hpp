#pragma once

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "hve/filter/filter.hpp"
#include "hve/hnsw/hnsw.hpp"
#include "hve/storage/wal.hpp"
#include "hve/textindex/inverted_index.hpp"

namespace hve {

struct CollectionConfig {
    std::string name;
    std::size_t dim = 0;
    Metric metric = Metric::Cosine;
    HnswParams hnsw;
    Bm25Params bm25;
    // Which fields of a point's "text" object go into keyword search, in this order.
    // Empty = every string field.
    std::vector<std::string> text_fields;
};

struct PlannerOptions {
    // Tuned on SIFT/GloVe-100k (docs/BENCHMARKS.md): an exact scan over 10k matches is faster
    // than filtered HNSW and has recall 1.0.
    std::size_t brute_force_max = 10000;     // filter matches <= this -> exact scan
    double brute_force_selectivity = 0.01;   // or fewer than 1% match -> exact scan
    std::size_t max_ef = 1000;               // cap for the widened beam in filtered search
    std::size_t hybrid_candidates = 4;       // each side fetches k * this before fusing
};

struct CollectionOptions {
    WalOptions wal;
    std::size_t keep_snapshots = 2;
    std::size_t snapshot_every_ops = 0;  // 0 = only on request
    PlannerOptions planner;
    std::size_t max_batch = 10000;       // points per upsert
};

struct PointInput {
    std::string id;
    std::vector<float> vector;
    Json text;      // string, object of fields, or null
    Json metadata;  // flat object or null
};

struct PointView {
    std::string id;
    Json metadata;
    std::vector<float> vector;  // only if asked for
};

enum class FusionType { Rrf, Weighted };

struct Fusion {
    FusionType type = FusionType::Rrf;
    double rrf_k = 60.0;  // RRF constant
    double alpha = 0.5;   // weighted: share of the vector score
};

struct SearchRequest {
    std::optional<std::vector<float>> vector;
    std::optional<std::string> text;
    std::size_t k = 10;
    std::size_t ef = 0;  // 0 = collection default
    Json filter;         // null or {} = no filter
    Fusion fusion;
    bool with_metadata = true;
    bool with_vector = false;
    std::optional<std::chrono::steady_clock::time_point> deadline;
};

struct SearchHit {
    std::string id;
    float score;  // higher is better (see Collection::search)
    Json metadata;
    std::vector<float> vector;
};

struct SearchResult {
    std::vector<SearchHit> hits;
    std::string plan;  // which path the planner took, e.g. "hnsw_filtered+bm25+rrf"
};

struct CollectionStats {
    std::size_t points = 0;          // live points
    std::size_t deleted = 0;         // tombstoned graph nodes (old versions + deletes)
    std::size_t graph_nodes = 0;
    std::size_t text_docs = 0;
    std::size_t memory_bytes = 0;
    Lsn last_lsn = 0;
    Lsn last_snapshot_lsn = 0;
};

}  // namespace hve
