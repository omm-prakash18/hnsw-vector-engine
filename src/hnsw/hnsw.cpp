#include "hve/hnsw/hnsw.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>

#include "hve/util/bytes.hpp"

namespace hve {

namespace {

// Generation-stamped visited set, one per thread. Starting a new search is O(1):
// bump the generation instead of clearing the array.
struct VisitedSet {
    std::vector<std::uint32_t> stamp;
    std::uint32_t gen = 0;

    void reset(std::size_t n) {
        if (stamp.size() < n) stamp.resize(n, 0);
        if (++gen == 0) {  // wrapped: old stamps could look current, so clear once
            std::fill(stamp.begin(), stamp.end(), 0);
            gen = 1;
        }
    }
    bool visit(Id id) {
        if (stamp[id] == gen) return false;
        stamp[id] = gen;
        return true;
    }
};

thread_local VisitedSet tls_visited;
thread_local std::vector<Id> tls_links;

}  // namespace

Hnsw::Hnsw(std::size_t dim, Metric metric, HnswParams params, std::size_t initial_capacity)
    : dim_(dim), metric_(metric), dist_(distance_fn(metric)), p_(params), rng_(params.seed) {
    if (dim == 0) throw std::invalid_argument("dim must be > 0");
    if (p_.m < 2) throw std::invalid_argument("m must be >= 2");
    if (p_.m0 < p_.m) p_.m0 = p_.m;
    if (p_.ef_construction < p_.m) p_.ef_construction = p_.m;
    ml_ = 1.0 / std::log(static_cast<double>(p_.m));
    initial_capacity = std::max<std::size_t>(initial_capacity, 16);
    vectors_.resize(initial_capacity * dim_);
    nodes_.resize(initial_capacity);
    capacity_.store(initial_capacity, std::memory_order_release);
}

Hnsw::~Hnsw() = default;

int Hnsw::random_level() {
    double u;
    {
        std::lock_guard g(rng_mu_);
        u = std::uniform_real_distribution<double>(0.0, 1.0)(rng_);
    }
    const double r = -std::log(1.0 - u) * ml_;  // 1 - u is in (0, 1], so log is finite
    return std::min(static_cast<int>(r), kMaxLevel);
}

void Hnsw::grow_to_fit(Id id) {
    std::unique_lock g(grow_mu_);
    if (id < nodes_.size()) return;  // another thread already grew it
    const std::size_t cap = std::max<std::size_t>(nodes_.size() * 2, static_cast<std::size_t>(id) + 1);
    vectors_.resize(cap * dim_);
    nodes_.resize(cap);
    capacity_.store(cap, std::memory_order_release);
}

void Hnsw::copy_links(Id id, int layer, std::vector<Id>& out) const {
    const LayerLinks& l = nodes_[id]->links[layer];
    std::shared_lock g(l.mu);
    out.assign(l.ids.begin(), l.ids.end());
}

Hnsw::Cand Hnsw::greedy_descend(const float* q, Cand cur, int from_layer, int down_to) const {
    std::vector<Id>& links = tls_links;
    for (int layer = from_layer; layer > down_to; --layer) {
        bool changed = true;
        while (changed) {
            changed = false;
            copy_links(cur.id, layer, links);
            for (Id n : links) {
                const float d = dist(q, vec(n));
                if (d < cur.d) {
                    cur = {d, n};
                    changed = true;
                }
            }
        }
    }
    return cur;
}

template <class Accept>
std::vector<Hnsw::Cand> Hnsw::search_layer(const float* q, const std::vector<Cand>& entries,
                                           std::size_t ef, int layer, Accept&& accept) const {
    auto closer_first = [](const Cand& a, const Cand& b) { return a.d > b.d; };
    auto farther_first = [](const Cand& a, const Cand& b) { return a.d < b.d; };
    std::priority_queue<Cand, std::vector<Cand>, decltype(closer_first)> candidates(closer_first);
    std::priority_queue<Cand, std::vector<Cand>, decltype(farther_first)> top(farther_first);

    // Two heaps: `beam` holds the ef closest nodes seen, filtered or not, and decides when to
    // stop; `top` holds the ef closest nodes that pass `accept` and is the result. Stopping on
    // accepted nodes alone would walk most of the graph when a filter matches few points.
    std::priority_queue<Cand, std::vector<Cand>, decltype(farther_first)> beam(farther_first);

    VisitedSet& visited = tls_visited;
    visited.reset(nodes_.size());  // every linked id is < nodes_.size() while grow_mu_ is held

    for (const Cand& e : entries) {
        if (!visited.visit(e.id)) continue;
        candidates.push(e);
        beam.push(e);
        if (accept(e.id)) top.push(e);
    }
    while (beam.size() > ef) beam.pop();
    while (top.size() > ef) top.pop();
    float bound = beam.empty() ? std::numeric_limits<float>::infinity() : beam.top().d;

    std::vector<Id>& links = tls_links;
    while (!candidates.empty()) {
        const Cand c = candidates.top();
        if (c.d > bound && beam.size() >= ef) break;  // nothing closer can be found
        candidates.pop();

        copy_links(c.id, layer, links);
        for (Id n : links) {
            if (!visited.visit(n)) continue;
            const float d = dist(q, vec(n));
            if (beam.size() < ef || d < bound) {
                // Rejected nodes are still explored so the walk can pass through them.
                candidates.push({d, n});
                beam.push({d, n});
                if (beam.size() > ef) beam.pop();
                bound = beam.top().d;
                if (accept(n)) {
                    top.push({d, n});
                    if (top.size() > ef) top.pop();
                }
            }
        }
    }

    std::vector<Cand> out(top.size());
    for (std::size_t i = out.size(); i-- > 0;) {
        out[i] = top.top();
        top.pop();
    }
    return out;  // closest first
}

// Algorithm 4 of the HNSW paper. Keeps a candidate only if it is closer to the base node
// than to every neighbour already kept, which spreads links in different directions.
std::vector<Hnsw::Cand> Hnsw::select_neighbors(const std::vector<Cand>& sorted,
                                               std::size_t m) const {
    if (sorted.size() <= m) return sorted;
    std::vector<Cand> kept;
    std::vector<Cand> pruned;
    kept.reserve(m);
    for (const Cand& c : sorted) {
        if (kept.size() >= m) break;
        const float* cv = vec(c.id);
        bool good = true;
        for (const Cand& k : kept) {
            if (dist(cv, vec(k.id)) < c.d) {
                good = false;
                break;
            }
        }
        if (good) {
            kept.push_back(c);
        } else if (p_.keep_pruned) {
            pruned.push_back(c);
        }
    }
    for (std::size_t i = 0; i < pruned.size() && kept.size() < m; ++i) kept.push_back(pruned[i]);
    return kept;
}

void Hnsw::add_link(Id node, Id new_id, int layer) {
    Node& n = *nodes_[node];
    if (layer > n.level) return;
    const std::size_t cap = max_links(layer);
    LayerLinks& l = n.links[layer];

    std::unique_lock g(l.mu);  // the only lock held here: no deadlock possible
    if (std::find(l.ids.begin(), l.ids.end(), new_id) != l.ids.end()) return;
    if (l.ids.size() < cap) {
        l.ids.push_back(new_id);
        return;
    }
    // Full: choose the best `cap` links among the old ones plus the new one.
    const float* nv = vec(node);
    std::vector<Cand> c;
    c.reserve(l.ids.size() + 1);
    for (Id id : l.ids) c.push_back({dist(nv, vec(id)), id});
    c.push_back({dist(nv, vec(new_id)), new_id});
    std::sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) { return a.d < b.d; });
    const std::vector<Cand> sel = select_neighbors(c, cap);
    l.ids.clear();
    for (const Cand& s : sel) l.ids.push_back(s.id);
}

Id Hnsw::insert(std::span<const float> v) {
    if (v.size() != dim_) {
        throw std::invalid_argument("vector has " + std::to_string(v.size()) +
                                    " dims, index expects " + std::to_string(dim_));
    }
    const Id id = reserve(1);
    insert_reserved(id, v);
    return id;
}

Id Hnsw::reserve(std::size_t n) {
    if (n == 0) throw std::invalid_argument("reserve(0)");
    constexpr std::uint64_t kLimit = std::numeric_limits<std::uint32_t>::max();
    const std::uint64_t first = count_.fetch_add(n, std::memory_order_acq_rel);
    if (first + n > kLimit) {
        count_.fetch_sub(n, std::memory_order_acq_rel);
        throw std::length_error("index is full (2^32 - 1 vectors)");
    }
    const Id last = static_cast<Id>(first + n - 1);
    if (last >= capacity_.load(std::memory_order_acquire)) grow_to_fit(last);
    return static_cast<Id>(first);
}

void Hnsw::insert_reserved(Id id, std::span<const float> v) {
    if (v.size() != dim_) {
        throw std::invalid_argument("vector has " + std::to_string(v.size()) +
                                    " dims, index expects " + std::to_string(dim_));
    }
    if (id >= size()) throw std::out_of_range("id " + std::to_string(id) + " was not reserved");

    std::shared_lock grow(grow_mu_);
    if (nodes_[id]) throw std::logic_error("id " + std::to_string(id) + " is already filled");

    // 1. Store the vector and create the node. Nobody can reach it until it is linked.
    float* dst = vectors_.data() + static_cast<std::size_t>(id) * dim_;
    std::copy(v.begin(), v.end(), dst);
    if (metric_ == Metric::Cosine) normalize(dst, dim_);
    const float* q = dst;

    const int level = random_level();
    auto node = std::make_unique<Node>();
    node->level = level;
    node->links = std::make_unique<LayerLinks[]>(static_cast<std::size_t>(level) + 1);
    for (int l = 0; l <= level; ++l) node->links[l].ids.reserve(max_links(l));
    nodes_[id] = std::move(node);

    // 2. First node becomes the entry point.
    std::int64_t ep = entry_.load(std::memory_order_acquire);
    if (ep < 0) {
        std::lock_guard g(entry_mu_);
        ep = entry_.load(std::memory_order_acquire);
        if (ep < 0) {
            entry_.store(pack(id, level), std::memory_order_release);
            return;
        }
    }
    const int top = unpack_level(ep);
    Cand cur{dist(q, vec(unpack_id(ep))), unpack_id(ep)};

    // 3. Greedy walk down to the node's own top layer.
    cur = greedy_descend(q, cur, top, level);

    // 4. Connect on every layer from min(level, top) down to 0.
    std::vector<Cand> entries{cur};
    auto accept_all = [](Id) { return true; };
    for (int layer = std::min(level, top); layer >= 0; --layer) {
        std::vector<Cand> found = search_layer(q, entries, p_.ef_construction, layer, accept_all);
        std::erase_if(found, [id](const Cand& c) { return c.id == id; });
        const std::vector<Cand> chosen = select_neighbors(found, p_.m);
        {
            LayerLinks& own = nodes_[id]->links[layer];
            std::unique_lock g(own.mu);
            own.ids.clear();
            for (const Cand& c : chosen) own.ids.push_back(c.id);
        }
        for (const Cand& c : chosen) add_link(c.id, id, layer);
        if (!found.empty()) entries = std::move(found);
    }

    // 5. A node taller than the graph becomes the new entry point.
    if (level > top) {
        std::lock_guard g(entry_mu_);
        const std::int64_t now = entry_.load(std::memory_order_acquire);
        if (level > unpack_level(now)) entry_.store(pack(id, level), std::memory_order_release);
    }
}

std::vector<Hit> Hnsw::search(std::span<const float> query, std::size_t k, std::size_t ef,
                              const Filter* filter) const {
    if (query.size() != dim_) {
        throw std::invalid_argument("query has " + std::to_string(query.size()) +
                                    " dims, index expects " + std::to_string(dim_));
    }
    if (k == 0) return {};

    std::vector<float> qbuf;
    const float* q = query.data();
    if (metric_ == Metric::Cosine) {
        qbuf.assign(query.begin(), query.end());
        normalize(qbuf.data(), dim_);
        q = qbuf.data();
    }

    std::shared_lock grow(grow_mu_);
    const std::int64_t ep = entry_.load(std::memory_order_acquire);
    if (ep < 0) return {};

    Cand cur{dist(q, vec(unpack_id(ep))), unpack_id(ep)};
    cur = greedy_descend(q, cur, unpack_level(ep), 0);

    const std::size_t width = std::max(ef ? ef : p_.ef_search, k);
    auto accept = [&](Id id) {
        if (nodes_[id]->deleted.load(std::memory_order_relaxed)) return false;
        return filter == nullptr || (*filter)(id);
    };
    std::vector<Cand> found = search_layer(q, {cur}, width, 0, accept);

    std::vector<Hit> hits;
    hits.reserve(std::min(k, found.size()));
    for (std::size_t i = 0; i < found.size() && i < k; ++i) hits.push_back({found[i].id, found[i].d});
    return hits;
}

std::vector<Hit> Hnsw::brute_force(std::span<const float> query, std::size_t k,
                                   const Filter* filter) const {
    if (query.size() != dim_) throw std::invalid_argument("query has wrong dimension");
    std::vector<float> qbuf(query.begin(), query.end());
    if (metric_ == Metric::Cosine) normalize(qbuf.data(), dim_);

    std::shared_lock grow(grow_mu_);
    const std::size_t n = size();
    std::vector<Hit> all;
    all.reserve(n);
    for (Id i = 0; i < n; ++i) {
        if (!nodes_[i] || nodes_[i]->deleted.load(std::memory_order_relaxed)) continue;
        if (filter && !(*filter)(i)) continue;
        all.push_back({i, dist(qbuf.data(), vec(i))});
    }
    const std::size_t take = std::min(k, all.size());
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(take), all.end(),
                      [](const Hit& a, const Hit& b) { return a.distance < b.distance; });
    all.resize(take);
    return all;
}

std::vector<Hit> Hnsw::brute_force_ids(std::span<const float> query, std::span<const Id> ids,
                                       std::size_t k) const {
    if (query.size() != dim_) throw std::invalid_argument("query has wrong dimension");
    std::vector<float> qbuf(query.begin(), query.end());
    if (metric_ == Metric::Cosine) normalize(qbuf.data(), dim_);

    std::shared_lock grow(grow_mu_);
    const std::size_t n = size();
    std::vector<Hit> all;
    all.reserve(ids.size());
    for (Id i : ids) {
        // Callers pass ids they got from the index, so the node is filled; the checks only
        // guard against bad input.
        if (i >= n || !nodes_[i] || nodes_[i]->deleted.load(std::memory_order_relaxed)) continue;
        all.push_back({i, dist(qbuf.data(), vec(i))});
    }
    const std::size_t take = std::min(k, all.size());
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(take), all.end(),
                      [](const Hit& a, const Hit& b) {
                          return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
                      });
    all.resize(take);
    return all;
}

bool Hnsw::mark_deleted(Id id) {
    std::shared_lock grow(grow_mu_);
    if (id >= size() || !nodes_[id]) return false;
    bool expected = false;
    if (!nodes_[id]->deleted.compare_exchange_strong(expected, true)) return false;
    deleted_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool Hnsw::is_deleted(Id id) const {
    std::shared_lock grow(grow_mu_);
    return id < size() && nodes_[id] && nodes_[id]->deleted.load(std::memory_order_relaxed);
}

int Hnsw::max_level() const {
    const std::int64_t ep = entry_.load(std::memory_order_acquire);
    return ep < 0 ? -1 : unpack_level(ep);
}

int Hnsw::level_of(Id id) const {
    std::shared_lock grow(grow_mu_);
    if (id >= size() || !nodes_[id]) return -1;
    return nodes_[id]->level;
}

std::vector<Id> Hnsw::neighbors(Id id, int layer) const {
    std::shared_lock grow(grow_mu_);
    if (id >= size() || !nodes_[id] || layer < 0 || layer > nodes_[id]->level) return {};
    std::vector<Id> out;
    copy_links(id, layer, out);
    return out;
}

std::size_t Hnsw::memory_bytes() const {
    std::shared_lock grow(grow_mu_);
    std::size_t bytes = vectors_.capacity() * sizeof(float) +
                        nodes_.capacity() * sizeof(std::unique_ptr<Node>);
    const std::size_t n = size();
    for (Id i = 0; i < n; ++i) {
        if (!nodes_[i]) continue;
        bytes += sizeof(Node);
        for (int l = 0; l <= nodes_[i]->level; ++l) {
            bytes += sizeof(LayerLinks) + nodes_[i]->links[l].ids.capacity() * sizeof(Id);
        }
    }
    return bytes;
}

std::string Hnsw::check_invariants() const {
    std::shared_lock grow(grow_mu_);
    const std::size_t n = size();
    for (Id i = 0; i < n; ++i) {
        if (!nodes_[i]) return "node " + std::to_string(i) + " missing";
        const Node& node = *nodes_[i];
        for (int l = 0; l <= node.level; ++l) {
            const auto& ids = node.links[l].ids;
            if (ids.size() > max_links(l)) {
                return "node " + std::to_string(i) + " layer " + std::to_string(l) + " has " +
                       std::to_string(ids.size()) + " links";
            }
            std::vector<Id> sorted(ids);
            std::sort(sorted.begin(), sorted.end());
            if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
                return "node " + std::to_string(i) + " has duplicate links";
            }
            for (Id t : ids) {
                if (t == i) return "node " + std::to_string(i) + " links to itself";
                if (t >= n) return "node " + std::to_string(i) + " links to bad id";
                if (nodes_[t]->level < l) {
                    return "node " + std::to_string(i) + " links to a shorter node on layer " +
                           std::to_string(l);
                }
            }
        }
    }
    if (n > 0 && max_level() < 0) return "no entry point";
    return {};
}

std::vector<float> Hnsw::get_vector(Id id) const {
    std::shared_lock grow(grow_mu_);
    if (id >= size() || !nodes_[id]) throw std::out_of_range("no vector with id " + std::to_string(id));
    return std::vector<float>(vec(id), vec(id) + dim_);
}

// ---- snapshot format ---------------------------------------------------------------------
//   magic "HVEHNSW1" | u32 version
//   u64 dim | u8 metric | u64 m, m0, ef_construction, ef_search, seed | u8 keep_pruned
//   u64 count | i64 entry | u64 rng_len, rng text
//   f32 vectors[count * dim]
//   per node: u8 level | u8 deleted | per layer 0..level: u32 n, u32 ids[n]
// Integrity (checksums) is handled by the snapshot MANIFEST, not here.

namespace {
constexpr char kMagic[8] = {'H', 'V', 'E', 'H', 'N', 'S', 'W', '1'};
constexpr std::uint32_t kVersion = 1;
}  // namespace

void Hnsw::save(std::ostream& out) const {
    using bytes::write_pod;
    std::shared_lock grow(grow_mu_);
    const std::uint64_t n = size();
    for (std::uint64_t i = 0; i < n; ++i) {
        if (!nodes_[i]) throw std::logic_error("cannot save: id " + std::to_string(i) + " is reserved but empty");
    }

    out.write(kMagic, sizeof(kMagic));
    write_pod(out, kVersion);
    write_pod(out, static_cast<std::uint64_t>(dim_));
    write_pod(out, static_cast<std::uint8_t>(metric_));
    write_pod(out, static_cast<std::uint64_t>(p_.m));
    write_pod(out, static_cast<std::uint64_t>(p_.m0));
    write_pod(out, static_cast<std::uint64_t>(p_.ef_construction));
    write_pod(out, static_cast<std::uint64_t>(p_.ef_search));
    write_pod(out, p_.seed);
    write_pod(out, static_cast<std::uint8_t>(p_.keep_pruned));
    write_pod(out, n);
    write_pod(out, entry_.load(std::memory_order_acquire));

    std::string rng_state;
    {
        std::lock_guard g(rng_mu_);
        std::ostringstream ss;
        ss << rng_;
        rng_state = ss.str();
    }
    write_pod(out, static_cast<std::uint64_t>(rng_state.size()));
    out.write(rng_state.data(), static_cast<std::streamsize>(rng_state.size()));

    out.write(reinterpret_cast<const char*>(vectors_.data()),
              static_cast<std::streamsize>(n * dim_ * sizeof(float)));

    for (std::uint64_t i = 0; i < n; ++i) {
        const Node& node = *nodes_[i];
        write_pod(out, static_cast<std::uint8_t>(node.level));
        write_pod(out, static_cast<std::uint8_t>(node.deleted.load(std::memory_order_relaxed)));
        for (int l = 0; l <= node.level; ++l) {
            std::shared_lock g(node.links[l].mu);
            const auto& ids = node.links[l].ids;
            write_pod(out, static_cast<std::uint32_t>(ids.size()));
            out.write(reinterpret_cast<const char*>(ids.data()),
                      static_cast<std::streamsize>(ids.size() * sizeof(Id)));
        }
    }
    if (!out) throw std::runtime_error("failed to write hnsw snapshot");
}

std::unique_ptr<Hnsw> Hnsw::load(std::istream& in) {
    using bytes::read_pod;
    auto corrupt = [](const std::string& why) {
        return std::runtime_error("corrupt hnsw snapshot: " + why);
    };

    char magic[sizeof(kMagic)];
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) throw corrupt("bad magic");
    if (read_pod<std::uint32_t>(in) != kVersion) throw corrupt("unsupported version");

    const auto dim = read_pod<std::uint64_t>(in);
    const auto metric_raw = read_pod<std::uint8_t>(in);
    HnswParams p;
    p.m = read_pod<std::uint64_t>(in);
    p.m0 = read_pod<std::uint64_t>(in);
    p.ef_construction = read_pod<std::uint64_t>(in);
    p.ef_search = read_pod<std::uint64_t>(in);
    p.seed = read_pod<std::uint64_t>(in);
    p.keep_pruned = read_pod<std::uint8_t>(in) != 0;
    const auto n = read_pod<std::uint64_t>(in);
    const auto entry = read_pod<std::int64_t>(in);

    if (dim == 0 || dim > (1u << 16)) throw corrupt("bad dim");
    if (metric_raw > static_cast<std::uint8_t>(Metric::Dot)) throw corrupt("bad metric");
    if (p.m < 2 || p.m > 1024 || p.m0 < p.m || p.m0 > 4096) throw corrupt("bad m");
    if (n > std::numeric_limits<std::uint32_t>::max()) throw corrupt("bad count");

    auto h = std::make_unique<Hnsw>(static_cast<std::size_t>(dim), static_cast<Metric>(metric_raw), p,
                                    static_cast<std::size_t>(std::max<std::uint64_t>(n, 16)));

    const auto rng_len = read_pod<std::uint64_t>(in);
    if (rng_len > (1u << 20)) throw corrupt("bad rng state");
    std::string rng_state(static_cast<std::size_t>(rng_len), '\0');
    in.read(rng_state.data(), static_cast<std::streamsize>(rng_len));
    {
        std::istringstream ss(rng_state);
        ss >> h->rng_;
        if (!ss) throw corrupt("bad rng state");
    }

    in.read(reinterpret_cast<char*>(h->vectors_.data()),
            static_cast<std::streamsize>(n * dim * sizeof(float)));
    if (!in) throw corrupt("vectors truncated");

    std::size_t deleted = 0;
    for (std::uint64_t i = 0; i < n; ++i) {
        auto node = std::make_unique<Node>();
        node->level = read_pod<std::uint8_t>(in);
        if (node->level > kMaxLevel) throw corrupt("bad level");
        const bool del = read_pod<std::uint8_t>(in) != 0;
        node->deleted.store(del, std::memory_order_relaxed);
        deleted += del;
        node->links = std::make_unique<LayerLinks[]>(static_cast<std::size_t>(node->level) + 1);
        for (int l = 0; l <= node->level; ++l) {
            const auto cnt = read_pod<std::uint32_t>(in);
            if (cnt > h->max_links(l)) throw corrupt("too many links");
            auto& ids = node->links[l].ids;
            ids.resize(cnt);
            in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(cnt * sizeof(Id)));
            if (!in) throw corrupt("links truncated");
            for (Id t : ids) {
                if (t >= n) throw corrupt("link to bad id");
            }
        }
        h->nodes_[i] = std::move(node);
    }
    for (std::uint64_t i = 0; i < n; ++i) {
        for (int l = 1; l <= h->nodes_[i]->level; ++l) {
            for (Id t : h->nodes_[i]->links[l].ids) {
                if (h->nodes_[t]->level < l) throw corrupt("link to a shorter node");
            }
        }
    }

    if (n == 0) {
        if (entry != -1) throw corrupt("entry point in empty index");
    } else {
        if (entry < 0 || unpack_id(entry) >= n) throw corrupt("bad entry point");
        if (h->nodes_[unpack_id(entry)]->level != unpack_level(entry)) throw corrupt("bad entry level");
    }

    h->count_.store(n, std::memory_order_release);
    h->deleted_.store(deleted, std::memory_order_relaxed);
    h->entry_.store(entry, std::memory_order_release);
    return h;
}

}  // namespace hve
