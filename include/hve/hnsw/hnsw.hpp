#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <span>
#include <string>
#include <vector>

#include "hve/vecore/distance.hpp"

namespace hve {

struct HnswParams {
    std::size_t m = 16;                 // max links per node on layers > 0
    std::size_t m0 = 32;                // max links on layer 0
    std::size_t ef_construction = 200;  // beam width while inserting
    std::size_t ef_search = 64;         // default beam width while searching
    std::uint64_t seed = 42;            // makes level choice reproducible
    bool keep_pruned = false;           // fill empty link slots with pruned candidates
};

struct Hit {
    Id id;
    float distance;
};

// Returns true if an id may appear in the results.
using Filter = std::function<bool(Id)>;

// Hierarchical Navigable Small World graph (Malkov & Yashunin, 2016).
//
// Thread safety: insert(), search() and mark_deleted() may run from many threads at once.
// brute_force(), check_invariants() and memory_bytes() must not overlap with insert().
class Hnsw {
public:
    static constexpr int kMaxLevel = 16;

    Hnsw(std::size_t dim, Metric metric, HnswParams params = {},
         std::size_t initial_capacity = 1024);
    ~Hnsw();
    Hnsw(const Hnsw&) = delete;
    Hnsw& operator=(const Hnsw&) = delete;

    // Adds a vector and returns its internal id (0, 1, 2, ...).
    // Throws std::invalid_argument if the length is not dim().
    Id insert(std::span<const float> vec);

    // Two-step insert used by the durable layer, so ids can be fixed (and written to the WAL)
    // before the vectors go into the graph:
    //   Id first = reserve(n);                 // ids first .. first+n-1 now belong to the caller
    //   insert_reserved(first + i, vec_i);     // each reserved id exactly once, from any thread
    // A reserved id is invisible to search until insert_reserved() finishes.
    Id reserve(std::size_t n);
    void insert_reserved(Id id, std::span<const float> vec);

    // Copy of a stored vector (normalised if the metric is cosine).
    std::vector<float> get_vector(Id id) const;

    // Binary snapshot of the whole index, including the RNG state, so an index that is saved,
    // loaded and then given the same inserts ends up with the same graph.
    // Must not overlap with insert(); every reserved id must be filled.
    void save(std::ostream& out) const;
    // Throws std::runtime_error if the data is truncated or inconsistent.
    static std::unique_ptr<Hnsw> load(std::istream& in);

    // Approximate k nearest neighbours, closest first.
    // ef = 0 uses params().ef_search. Deleted ids and ids rejected by `filter` are never returned.
    std::vector<Hit> search(std::span<const float> query, std::size_t k, std::size_t ef = 0,
                            const Filter* filter = nullptr) const;

    // Exact k nearest neighbours by scanning every vector.
    std::vector<Hit> brute_force(std::span<const float> query, std::size_t k,
                                 const Filter* filter = nullptr) const;

    // Exact k nearest neighbours among the given ids only (deleted / unknown ids skipped).
    // Used by the query planner when a filter leaves few candidates. Safe during inserts.
    std::vector<Hit> brute_force_ids(std::span<const float> query, std::span<const Id> ids,
                                     std::size_t k) const;

    // Tombstones an id. Returns false if it was already deleted or does not exist.
    bool mark_deleted(Id id);
    bool is_deleted(Id id) const;

    // Number of ids handed out (reserved ones included).
    std::size_t size() const { return static_cast<std::size_t>(count_.load(std::memory_order_acquire)); }
    std::size_t deleted_count() const { return deleted_.load(std::memory_order_relaxed); }
    std::size_t dim() const { return dim_; }
    Metric metric() const { return metric_; }
    const HnswParams& params() const { return p_; }
    int max_level() const;
    std::size_t memory_bytes() const;

    // Copy of a node's links on one layer (for tests and debugging).
    std::vector<Id> neighbors(Id id, int layer) const;
    int level_of(Id id) const;

    // Checks graph rules: list sizes, no self links, valid ids, no duplicates.
    // Returns an empty string when everything holds, otherwise a description of the first problem.
    std::string check_invariants() const;

private:
    struct Cand {
        float d;
        Id id;
    };
    struct LayerLinks {
        mutable std::shared_mutex mu;
        std::vector<Id> ids;
    };
    struct Node {
        int level = 0;
        std::atomic<bool> deleted{false};
        std::unique_ptr<LayerLinks[]> links;  // links[0..level]
    };

    const float* vec(Id id) const { return vectors_.data() + static_cast<std::size_t>(id) * dim_; }
    float dist(const float* a, const float* b) const { return dist_(a, b, dim_); }
    std::size_t max_links(int layer) const { return layer == 0 ? p_.m0 : p_.m; }

    int random_level();
    void grow_to_fit(Id id);
    void copy_links(Id id, int layer, std::vector<Id>& out) const;
    Cand greedy_descend(const float* q, Cand cur, int from_layer, int down_to) const;

    template <class Accept>
    std::vector<Cand> search_layer(const float* q, const std::vector<Cand>& entries, std::size_t ef,
                                   int layer, Accept&& accept) const;

    std::vector<Cand> select_neighbors(const std::vector<Cand>& sorted, std::size_t m) const;
    void add_link(Id node, Id new_id, int layer);

    static std::int64_t pack(Id id, int level) {
        return (static_cast<std::int64_t>(level) << 32) | static_cast<std::int64_t>(id);
    }
    static Id unpack_id(std::int64_t e) { return static_cast<Id>(e & 0xffffffff); }
    static int unpack_level(std::int64_t e) { return static_cast<int>(e >> 32); }

    std::size_t dim_;
    Metric metric_;
    DistanceFn dist_;
    HnswParams p_;
    double ml_;

    // Shared by insert/search; exclusive only while the storage below grows.
    mutable std::shared_mutex grow_mu_;
    std::vector<float> vectors_;
    std::vector<std::unique_ptr<Node>> nodes_;
    std::atomic<std::size_t> capacity_{0};
    std::atomic<std::uint64_t> count_{0};
    std::atomic<std::size_t> deleted_{0};

    std::mutex entry_mu_;
    std::atomic<std::int64_t> entry_{-1};  // pack(id, level), -1 when empty

    mutable std::mutex rng_mu_;
    std::mt19937_64 rng_;
};

}  // namespace hve
