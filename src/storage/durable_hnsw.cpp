#include "hve/storage/durable_hnsw.hpp"

#include <fstream>
#include <map>
#include <sstream>

#include "hve/storage/errors.hpp"
#include "hve/storage/file.hpp"
#include "hve/util/bytes.hpp"

namespace hve {

namespace fs = std::filesystem;

namespace {

constexpr const char* kConf = "index.conf";
constexpr const char* kGraph = "graph.bin";

Metric parse_metric(const std::string& s) {
    if (s == "l2") return Metric::L2;
    if (s == "cosine") return Metric::Cosine;
    if (s == "dot") return Metric::Dot;
    throw CorruptionError("unknown metric in index.conf: " + s);
}

std::string format_conf(std::size_t dim, Metric metric, const HnswParams& p) {
    std::ostringstream o;
    o << "dim " << dim << "\n"
      << "metric " << to_string(metric) << "\n"
      << "m " << p.m << "\n"
      << "m0 " << p.m0 << "\n"
      << "ef_construction " << p.ef_construction << "\n"
      << "ef_search " << p.ef_search << "\n"
      << "seed " << p.seed << "\n"
      << "keep_pruned " << (p.keep_pruned ? 1 : 0) << "\n";
    return o.str();
}

void read_conf(const fs::path& path, std::size_t& dim, Metric& metric, HnswParams& p) {
    std::ifstream in(path);
    if (!in) throw IoError("cannot read " + path.string());
    std::map<std::string, std::string> kv;
    std::string k, v;
    while (in >> k >> v) kv[k] = v;
    auto get = [&](const char* key) -> const std::string& {
        auto it = kv.find(key);
        if (it == kv.end()) throw CorruptionError(std::string("index.conf is missing ") + key);
        return it->second;
    };
    dim = std::stoull(get("dim"));
    metric = parse_metric(get("metric"));
    p.m = std::stoull(get("m"));
    p.m0 = std::stoull(get("m0"));
    p.ef_construction = std::stoull(get("ef_construction"));
    p.ef_search = std::stoull(get("ef_search"));
    p.seed = std::stoull(get("seed"));
    p.keep_pruned = get("keep_pruned") == "1";
}

// Upsert payload: u32 first_id | u32 count | u32 dim | f32 vectors[count * dim]
std::string encode_upsert(Id first, const std::vector<std::vector<float>>& vecs, std::size_t dim) {
    std::string s;
    s.reserve(12 + vecs.size() * dim * sizeof(float));
    bytes::put_u32(s, first);
    bytes::put_u32(s, static_cast<std::uint32_t>(vecs.size()));
    bytes::put_u32(s, static_cast<std::uint32_t>(dim));
    for (const auto& v : vecs) s.append(reinterpret_cast<const char*>(v.data()), dim * sizeof(float));
    return s;
}

// Delete payload: u32 count | u32 ids[count]
std::string encode_delete(const std::vector<Id>& ids) {
    std::string s;
    bytes::put_u32(s, static_cast<std::uint32_t>(ids.size()));
    for (Id id : ids) bytes::put_u32(s, id);
    return s;
}

}  // namespace

std::unique_ptr<DurableHnsw> DurableHnsw::open(const fs::path& dir, std::size_t dim, Metric metric,
                                               HnswParams params, DurableOptions opts) {
    fs::create_directories(dir);
    std::unique_ptr<DurableHnsw> d(new DurableHnsw());
    d->dir_ = dir;
    d->opts_ = opts;
    if (d->opts_.keep_snapshots == 0) d->opts_.keep_snapshots = 1;

    // 1. Config: the stored one wins; the caller's dim and metric must agree with it.
    const fs::path conf = dir / kConf;
    if (fs::exists(conf)) {
        std::size_t sdim = 0;
        Metric smetric{};
        read_conf(conf, sdim, smetric, params);
        if (sdim != dim || smetric != metric) {
            throw std::invalid_argument("index in " + dir.string() + " has dim " + std::to_string(sdim) +
                                        " and metric " + std::string(to_string(smetric)) +
                                        ", but dim " + std::to_string(dim) + " and metric " +
                                        std::string(to_string(metric)) + " were requested");
        }
    } else {
        write_file_atomic(conf, format_conf(dim, metric, params));
    }

    // 2. Newest valid snapshot, or an empty index.
    remove_temp_snapshots(dir);
    Lsn base = 0;
    if (auto snap = latest_valid_snapshot(dir, &d->recovery_.skipped_snapshots)) {
        std::ifstream in(snap->dir / kGraph, std::ios::binary);
        if (!in) throw IoError("cannot open " + (snap->dir / kGraph).string());
        try {
            d->index_ = Hnsw::load(in);
        } catch (const std::runtime_error& e) {
            throw CorruptionError(std::string("snapshot passed its checksums but did not load: ") + e.what());
        }
        if (d->index_->dim() != dim || d->index_->metric() != metric) {
            throw CorruptionError("snapshot does not match index.conf");
        }
        base = snap->lsn;
    } else {
        d->index_ = std::make_unique<Hnsw>(dim, metric, params);
    }
    d->recovery_.snapshot_lsn = base;

    // 3. Replay the WAL after the snapshot.
    WalOpenResult wr = Wal::open(dir / "wal", opts.wal);
    d->wal_ = std::move(wr.wal);
    d->recovery_.truncated_bytes = wr.truncated_bytes;
    if (!wr.records.empty() && wr.records.front().lsn > base + 1) {
        throw CorruptionError("WAL starts at lsn " + std::to_string(wr.records.front().lsn) +
                              " but the snapshot only covers up to " + std::to_string(base) +
                              "; records in between are missing");
    }
    for (const Record& r : wr.records) {
        if (r.lsn <= base) continue;
        d->apply(r);
        ++d->recovery_.replayed_records;
    }
    if (d->wal_->last_lsn() < base) d->wal_->advance_to(base);
    return d;
}

DurableHnsw::~DurableHnsw() = default;

void DurableHnsw::apply(const Record& r) {
    const std::string& p = r.payload;
    auto need = [&](std::size_t n) {
        if (p.size() < n) throw CorruptionError("WAL record " + std::to_string(r.lsn) + " is too short");
    };
    switch (r.type) {
        case RecordType::Upsert: {
            need(12);
            const Id first = bytes::get_u32(p.data());
            const std::uint32_t count = bytes::get_u32(p.data() + 4);
            const std::uint32_t dim = bytes::get_u32(p.data() + 8);
            if (dim != index_->dim()) throw CorruptionError("WAL record has the wrong dimension");
            need(12 + static_cast<std::size_t>(count) * dim * sizeof(float));
            if (count == 0) return;
            const Id got = index_->reserve(count);
            if (got != first) {
                throw CorruptionError("WAL record " + std::to_string(r.lsn) + " expects id " +
                                      std::to_string(first) + " but replay is at " + std::to_string(got));
            }
            std::vector<float> v(dim);
            for (std::uint32_t i = 0; i < count; ++i) {
                std::memcpy(v.data(), p.data() + 12 + static_cast<std::size_t>(i) * dim * sizeof(float),
                            dim * sizeof(float));
                index_->insert_reserved(first + i, v);
            }
            return;
        }
        case RecordType::Delete: {
            need(4);
            const std::uint32_t count = bytes::get_u32(p.data());
            need(4 + static_cast<std::size_t>(count) * 4);
            for (std::uint32_t i = 0; i < count; ++i) index_->mark_deleted(bytes::get_u32(p.data() + 4 + i * 4));
            return;
        }
        default:
            throw CorruptionError("unexpected WAL record type " +
                                  std::to_string(static_cast<int>(r.type)) + " at lsn " + std::to_string(r.lsn));
    }
}

void DurableHnsw::check_ok() const {
    if (failed_.load()) {
        throw IoError("index is read-only after a failed WAL write; restart to recover");
    }
}

Id DurableHnsw::insert(std::span<const float> vec) {
    return insert_batch({std::vector<float>(vec.begin(), vec.end())}).front();
}

std::vector<Id> DurableHnsw::insert_batch(const std::vector<std::vector<float>>& vecs) {
    if (vecs.empty()) return {};
    for (const auto& v : vecs) {
        if (v.size() != index_->dim()) {
            throw std::invalid_argument("vector has " + std::to_string(v.size()) + " dims, index expects " +
                                        std::to_string(index_->dim()));
        }
    }
    std::shared_lock w(write_mu_);
    check_ok();

    Id first;
    Lsn lsn;
    {
        std::lock_guard order(order_mu_);
        first = index_->reserve(vecs.size());
        try {
            lsn = wal_->write(RecordType::Upsert, encode_upsert(first, vecs, index_->dim()));
        } catch (...) {
            // Ids are reserved but will never be filled: stop accepting writes.
            failed_ = true;
            throw;
        }
    }
    try {
        wal_->wait_durable(lsn);
    } catch (...) {
        failed_ = true;
        throw;
    }

    std::vector<Id> ids(vecs.size());
    for (std::size_t i = 0; i < vecs.size(); ++i) {
        ids[i] = first + static_cast<Id>(i);
        index_->insert_reserved(ids[i], vecs[i]);
    }
    return ids;
}

std::size_t DurableHnsw::remove(const std::vector<Id>& ids) {
    if (ids.empty()) return 0;
    std::shared_lock w(write_mu_);
    check_ok();
    for (Id id : ids) {
        if (id >= index_->size()) throw std::out_of_range("no vector with id " + std::to_string(id));
    }
    try {
        wal_->append(RecordType::Delete, encode_delete(ids));
    } catch (...) {
        failed_ = true;
        throw;
    }
    std::size_t n = 0;
    for (Id id : ids) n += index_->mark_deleted(id);
    return n;
}

Lsn DurableHnsw::snapshot() {
    Lsn lsn;
    {
        std::unique_lock w(write_mu_);  // every reserved id is filled while we hold this
        check_ok();
        lsn = wal_->last_lsn();
        wal_->sync();
        write_snapshot(dir_, lsn, {{kGraph, [&](std::ostream& out) { index_->save(out); }}});
        wal_->rotate();  // so the segment we just covered can be dropped
    }
    prune_snapshots(dir_, opts_.keep_snapshots);
    // Keep the WAL from the OLDEST kept snapshot onward, so falling back to it still works.
    const auto kept = list_snapshots(dir_);
    if (!kept.empty()) wal_->truncate_through(kept.back().lsn);
    return lsn;
}

}  // namespace hve
