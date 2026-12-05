#include "hve/engine/collection.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_set>

#include "hve/engine/errors.hpp"
#include "hve/engine/fusion.hpp"
#include "hve/storage/errors.hpp"
#include "hve/storage/file.hpp"
#include "hve/util/bytes.hpp"

namespace hve {

namespace fs = std::filesystem;

namespace {

constexpr const char* kConfigFile = "collection.json";
constexpr std::size_t kMaxIdBytes = 512;

// ---- config -------------------------------------------------------------------------------

Metric metric_from(const std::string& s) {
    if (s == "l2") return Metric::L2;
    if (s == "cosine") return Metric::Cosine;
    if (s == "dot") return Metric::Dot;
    throw BadRequest("\"metric\" must be \"l2\", \"cosine\" or \"dot\"");
}

std::size_t uint_field(const Json& obj, const char* key, std::size_t def, std::size_t lo, std::size_t hi,
                       const std::string& where) {
    if (!obj.contains(key)) return def;
    const Json& v = obj.at(key);
    if (!v.is_number_integer() || v.get<std::int64_t>() < 0) {
        throw BadRequest("\"" + where + key + "\" must be a non-negative integer");
    }
    const auto x = v.get<std::uint64_t>();
    if (x < lo || x > hi) {
        throw BadRequest("\"" + where + key + "\" must be between " + std::to_string(lo) + " and " + std::to_string(hi));
    }
    return static_cast<std::size_t>(x);
}

double num_field(const Json& obj, const char* key, double def, double lo, double hi, const std::string& where) {
    if (!obj.contains(key)) return def;
    const Json& v = obj.at(key);
    if (!v.is_number()) throw BadRequest("\"" + where + key + "\" must be a number");
    const double x = v.get<double>();
    if (!(x >= lo && x <= hi)) {
        throw BadRequest("\"" + where + key + "\" must be between " + std::to_string(lo) + " and " + std::to_string(hi));
    }
    return x;
}

// ---- WAL payloads -------------------------------------------------------------------------
// Upsert: u32 first | u32 count | u32 dim | per point: str id, f32[dim], str text, str meta-json
// Delete: u64 watermark | u32 count | per id: str id
// str = u32 length + bytes

void put_str(std::string& s, std::string_view v) {
    bytes::put_u32(s, static_cast<std::uint32_t>(v.size()));
    s.append(v);
}

struct Reader {
    const std::string& s;
    Lsn lsn;
    std::size_t pos = 0;

    void need(std::size_t n) {
        if (s.size() - pos < n) throw CorruptionError("WAL record " + std::to_string(lsn) + " is truncated");
    }
    std::uint32_t u32() {
        need(4);
        const auto v = bytes::get_u32(s.data() + pos);
        pos += 4;
        return v;
    }
    std::uint64_t u64() {
        need(8);
        const auto v = bytes::get_u64(s.data() + pos);
        pos += 8;
        return v;
    }
    std::string str() {
        const auto n = u32();
        need(n);
        std::string out = s.substr(pos, n);
        pos += n;
        return out;
    }
    void floats(float* out, std::size_t n) {
        need(n * sizeof(float));
        std::memcpy(out, s.data() + pos, n * sizeof(float));
        pos += n * sizeof(float);
    }
};

}  // namespace

// ---- config JSON ---------------------------------------------------------------------------

Json config_to_json(const CollectionConfig& c) {
    return Json{
        {"name", c.name},
        {"dim", c.dim},
        {"metric", std::string(to_string(c.metric))},
        {"hnsw",
         {{"m", c.hnsw.m},
          {"m0", c.hnsw.m0},
          {"ef_construction", c.hnsw.ef_construction},
          {"ef_search", c.hnsw.ef_search},
          {"seed", c.hnsw.seed},
          {"keep_pruned", c.hnsw.keep_pruned}}},
        {"bm25", {{"k1", c.bm25.k1}, {"b", c.bm25.b}}},
        {"text_fields", c.text_fields},
    };
}

CollectionConfig config_from_json(const Json& j) {
    if (!j.is_object()) throw BadRequest("collection config must be a JSON object");
    CollectionConfig c;
    if (!j.contains("name") || !j["name"].is_string()) throw BadRequest("\"name\" is required and must be a string");
    c.name = j["name"].get<std::string>();
    if (!j.contains("dim")) throw BadRequest("\"dim\" is required");
    c.dim = uint_field(j, "dim", 0, 1, 65536, "");
    if (j.contains("metric")) {
        if (!j["metric"].is_string()) throw BadRequest("\"metric\" must be a string");
        c.metric = metric_from(j["metric"].get<std::string>());
    }
    if (j.contains("hnsw")) {
        const Json& h = j["hnsw"];
        if (!h.is_object()) throw BadRequest("\"hnsw\" must be an object");
        c.hnsw.m = uint_field(h, "m", 16, 2, 128, "hnsw.");
        c.hnsw.m0 = uint_field(h, "m0", c.hnsw.m * 2, c.hnsw.m, 512, "hnsw.");
        c.hnsw.ef_construction = uint_field(h, "ef_construction", 200, c.hnsw.m, 4096, "hnsw.");
        c.hnsw.ef_search = uint_field(h, "ef_search", 64, 1, 4096, "hnsw.");
        if (h.contains("seed")) {
            if (!h["seed"].is_number_unsigned()) throw BadRequest("\"hnsw.seed\" must be a non-negative integer");
            c.hnsw.seed = h["seed"].get<std::uint64_t>();
        }
        if (h.contains("keep_pruned")) {
            if (!h["keep_pruned"].is_boolean()) throw BadRequest("\"hnsw.keep_pruned\" must be true or false");
            c.hnsw.keep_pruned = h["keep_pruned"].get<bool>();
        }
    }
    if (j.contains("bm25")) {
        const Json& b = j["bm25"];
        if (!b.is_object()) throw BadRequest("\"bm25\" must be an object");
        c.bm25.k1 = static_cast<float>(num_field(b, "k1", 1.2, 0.0, 10.0, "bm25."));
        c.bm25.b = static_cast<float>(num_field(b, "b", 0.75, 0.0, 1.0, "bm25."));
    }
    if (j.contains("text_fields")) {
        const Json& t = j["text_fields"];
        if (!t.is_array()) throw BadRequest("\"text_fields\" must be an array of strings");
        for (const auto& f : t) {
            if (!f.is_string() || f.get<std::string>().empty()) throw BadRequest("\"text_fields\" must be an array of non-empty strings");
            c.text_fields.push_back(f.get<std::string>());
        }
    }
    return c;
}

// ---- open / create -------------------------------------------------------------------------

std::unique_ptr<Collection> Collection::create(const fs::path& dir, CollectionConfig cfg, CollectionOptions opts) {
    if (fs::exists(dir / kConfigFile)) throw Conflict("collection \"" + cfg.name + "\" already exists");
    fs::create_directories(dir);
    write_file_atomic(dir / kConfigFile, config_to_json(cfg).dump(2));
    return open(dir, opts);
}

std::unique_ptr<Collection> Collection::open(const fs::path& dir, CollectionOptions opts) {
    std::unique_ptr<Collection> c(new Collection());
    c->dir_ = dir;
    c->opts_ = opts;
    {
        std::ifstream in(dir / kConfigFile);
        if (!in) throw IoError("cannot read " + (dir / kConfigFile).string());
        const Json j = Json::parse(in, nullptr, /*allow_exceptions=*/false);
        if (j.is_discarded()) throw CorruptionError("collection.json is not valid JSON");
        try {
            c->cfg_ = config_from_json(j);
        } catch (const BadRequest& e) {
            throw CorruptionError(std::string("collection.json: ") + e.what());
        }
    }

    Lsn base = 0;
    c->load_state(dir, base);
    c->recovery_.snapshot_lsn = base;
    c->last_snapshot_lsn_ = base;

    WalOpenResult wr = Wal::open(dir / "wal", opts.wal);
    c->wal_ = std::move(wr.wal);
    c->recovery_.truncated_bytes = wr.truncated_bytes;
    if (!wr.records.empty() && wr.records.front().lsn > base + 1) {
        throw CorruptionError("WAL starts at lsn " + std::to_string(wr.records.front().lsn) +
                              " but the snapshot only covers up to " + std::to_string(base));
    }
    for (const Record& r : wr.records) {
        if (r.lsn <= base) continue;
        c->apply(r);
        ++c->recovery_.replayed_records;
    }
    if (c->wal_->last_lsn() < base) c->wal_->advance_to(base);
    return c;
}

void Collection::load_state(const fs::path& dir, Lsn& base) {
    remove_temp_snapshots(dir);
    auto snap = latest_valid_snapshot(dir, &recovery_.skipped_snapshots);
    if (!snap) {
        hnsw_ = std::make_unique<Hnsw>(cfg_.dim, cfg_.metric, cfg_.hnsw);
        text_ = std::make_unique<InvertedIndex>(cfg_.bm25);
        meta_ = std::make_unique<MetadataStore>();
        return;
    }
    auto open_part = [&](const char* name) {
        auto in = std::make_unique<std::ifstream>(snap->dir / name, std::ios::binary);
        if (!*in) throw IoError("cannot open " + (snap->dir / name).string());
        return in;
    };
    try {
        hnsw_ = Hnsw::load(*open_part("graph.bin"));
        text_ = InvertedIndex::load(*open_part("text.bin"));
        meta_ = MetadataStore::load(*open_part("meta.bin"));
        auto in = open_part("ids.bin");
        const auto n = bytes::read_pod<std::uint64_t>(*in);
        if (n != hnsw_->size()) throw std::runtime_error("ids.bin does not match the graph");
        name_of_.resize(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < n; ++i) {
            const auto len = bytes::read_pod<std::uint32_t>(*in);
            if (len > kMaxIdBytes) throw std::runtime_error("bad id length");
            name_of_[i].resize(len);
            in->read(name_of_[i].data(), len);
            if (!*in) throw std::runtime_error("ids.bin is truncated");
            if (len > 0 && !id_of_.emplace(name_of_[i], static_cast<Id>(i)).second) {
                throw std::runtime_error("duplicate id in ids.bin");
            }
        }
    } catch (const IoError&) {
        throw;
    } catch (const std::exception& e) {
        throw CorruptionError(std::string("snapshot passed its checksums but did not load: ") + e.what());
    }
    if (hnsw_->dim() != cfg_.dim || hnsw_->metric() != cfg_.metric) {
        throw CorruptionError("snapshot does not match collection.json");
    }
    base = snap->lsn;
}

Collection::~Collection() = default;

// ---- replay ------------------------------------------------------------------------------

void Collection::apply(const Record& r) {
    Reader rd{r.payload, r.lsn};
    switch (r.type) {
        case RecordType::Upsert: {
            const Id first = rd.u32();
            const std::uint32_t count = rd.u32();
            const std::uint32_t dim = rd.u32();
            if (dim != cfg_.dim) throw CorruptionError("WAL record " + std::to_string(r.lsn) + " has the wrong dimension");
            std::vector<PointInput> pts(count);
            std::vector<std::string> texts(count);
            for (std::uint32_t i = 0; i < count; ++i) {
                pts[i].id = rd.str();
                pts[i].vector.resize(dim);
                rd.floats(pts[i].vector.data(), dim);
                texts[i] = rd.str();
                const std::string m = rd.str();
                pts[i].metadata = Json::parse(m, nullptr, false);
                if (pts[i].metadata.is_discarded()) throw CorruptionError("bad metadata in WAL record " + std::to_string(r.lsn));
            }
            if (count == 0) return;
            const Id got = hnsw_->reserve(count);
            if (got != first) {
                throw CorruptionError("WAL record " + std::to_string(r.lsn) + " expects id " + std::to_string(first) +
                                      " but replay is at " + std::to_string(got));
            }
            apply_upsert(first, pts, texts);
            return;
        }
        case RecordType::Delete: {
            const std::uint64_t watermark = rd.u64();
            const std::uint32_t count = rd.u32();
            std::vector<std::string> ids(count);
            for (auto& id : ids) id = rd.str();
            apply_delete(watermark, ids);
            return;
        }
        default:
            throw CorruptionError("unexpected WAL record type at lsn " + std::to_string(r.lsn));
    }
}

// ---- write path --------------------------------------------------------------------------

void Collection::check_ok() const {
    if (failed_.load()) throw IoError("collection is read-only after a failed WAL write; restart the server");
}

std::string Collection::join_text(const Json& text) const {
    if (text.is_null()) return {};
    if (text.is_string()) return text.get<std::string>();
    if (!text.is_object()) throw BadRequest("\"text\" must be a string or an object of strings");
    std::string out;
    auto add = [&](const Json& v) {
        if (!v.is_string()) return;
        if (!out.empty()) out.push_back('\n');
        out += v.get_ref<const std::string&>();
    };
    if (cfg_.text_fields.empty()) {
        for (const auto& [_, v] : text.items()) add(v);
    } else {
        for (const auto& f : cfg_.text_fields) {
            auto it = text.find(f);
            if (it != text.end()) add(*it);
        }
    }
    return out;
}

void Collection::validate(const std::vector<PointInput>& points) const {
    if (points.empty()) throw BadRequest("\"points\" must not be empty");
    if (points.size() > opts_.max_batch) {
        throw BadRequest("at most " + std::to_string(opts_.max_batch) + " points per request");
    }
    std::unordered_set<std::string_view> seen;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& p = points[i];
        const std::string where = "points[" + std::to_string(i) + "]";
        if (p.id.empty() || p.id.size() > kMaxIdBytes) {
            throw BadRequest(where + ".id must be 1 to " + std::to_string(kMaxIdBytes) + " bytes");
        }
        if (!seen.insert(p.id).second) throw BadRequest(where + ".id \"" + p.id + "\" appears twice in one request");
        if (p.vector.size() != cfg_.dim) {
            throw BadRequest(where + ".vector has " + std::to_string(p.vector.size()) + " dims, collection expects " +
                             std::to_string(cfg_.dim));
        }
        for (float x : p.vector) {
            if (!std::isfinite(x)) throw BadRequest(where + ".vector contains NaN or infinity");
        }
        try {
            validate_metadata(p.metadata);
        } catch (const FilterError& e) {
            throw FilterError(where + ": " + e.what());
        }
    }
}

Collection::UpsertResult Collection::upsert(std::vector<PointInput> points) {
    validate(points);
    std::vector<std::string> texts(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) texts[i] = join_text(points[i].text);

    // Everything except the first id can be encoded before taking any lock.
    std::string body;
    for (std::size_t i = 0; i < points.size(); ++i) {
        put_str(body, points[i].id);
        body.append(reinterpret_cast<const char*>(points[i].vector.data()), cfg_.dim * sizeof(float));
        put_str(body, texts[i]);
        put_str(body, points[i].metadata.is_null() ? "null" : points[i].metadata.dump());
    }

    std::shared_lock w(write_mu_);
    check_ok();
    Id first;
    Lsn lsn;
    {
        std::lock_guard order(order_mu_);
        first = hnsw_->reserve(points.size());
        std::string payload;
        payload.reserve(12 + body.size());
        bytes::put_u32(payload, first);
        bytes::put_u32(payload, static_cast<std::uint32_t>(points.size()));
        bytes::put_u32(payload, static_cast<std::uint32_t>(cfg_.dim));
        payload += body;
        try {
            lsn = wal_->write(RecordType::Upsert, payload);
        } catch (...) {
            failed_ = true;  // reserved ids can never be filled now
            throw;
        }
    }
    try {
        wal_->wait_durable(lsn);
    } catch (...) {
        failed_ = true;
        throw;
    }
    apply_upsert(first, points, texts);
    ops_since_snapshot_ += points.size();
    w.unlock();
    maybe_auto_snapshot();
    return {points.size(), lsn};
}

void Collection::apply_upsert(Id first, const std::vector<PointInput>& points, const std::vector<std::string>& texts) {
    // Graph inserts run outside the state lock so batches from many threads overlap.
    for (std::size_t i = 0; i < points.size(); ++i) hnsw_->insert_reserved(first + static_cast<Id>(i), points[i].vector);

    std::unique_lock st(state_mu_);
    const std::size_t end = static_cast<std::size_t>(first) + points.size();
    if (name_of_.size() < end) name_of_.resize(end);
    for (std::size_t i = 0; i < points.size(); ++i) {
        const Id id = first + static_cast<Id>(i);
        const std::string& name = points[i].id;

        auto del = deleted_below_.find(name);
        if (del != deleted_below_.end() && id < del->second) {
            hnsw_->mark_deleted(id);  // a later delete already covers this write
            continue;
        }
        auto it = id_of_.find(name);
        if (it != id_of_.end()) {
            if (it->second > id) {
                hnsw_->mark_deleted(id);  // a newer version already landed
                continue;
            }
            retire_locked(it->second);
            it->second = id;
        } else {
            id_of_.emplace(name, id);
        }
        name_of_[id] = name;
        if (!texts[i].empty()) text_->add_document(id, texts[i]);
        meta_->set(id, points[i].metadata);
    }
}

void Collection::retire_locked(Id id) {
    hnsw_->mark_deleted(id);
    text_->remove_document(id);
    meta_->remove(id);
    if (id < name_of_.size()) name_of_[id].clear();
}

std::size_t Collection::remove(const std::vector<std::string>& ids) {
    if (ids.empty()) return 0;
    for (const auto& id : ids) {
        if (id.empty() || id.size() > kMaxIdBytes) throw BadRequest("ids must be 1 to " + std::to_string(kMaxIdBytes) + " bytes");
    }
    std::shared_lock w(write_mu_);
    check_ok();
    std::uint64_t watermark;
    Lsn lsn;
    {
        std::lock_guard order(order_mu_);
        watermark = hnsw_->size();  // every write ordered before this delete has an Id below this
        std::string payload;
        bytes::put_u64(payload, watermark);
        bytes::put_u32(payload, static_cast<std::uint32_t>(ids.size()));
        for (const auto& id : ids) put_str(payload, id);
        try {
            lsn = wal_->write(RecordType::Delete, payload);
        } catch (...) {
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
    const std::size_t n = apply_delete(watermark, ids);
    ops_since_snapshot_ += ids.size();
    w.unlock();
    maybe_auto_snapshot();
    return n;
}

std::size_t Collection::apply_delete(std::uint64_t watermark, const std::vector<std::string>& ids) {
    std::unique_lock st(state_mu_);
    std::size_t n = 0;
    for (const auto& name : ids) {
        auto& wm = deleted_below_[name];
        wm = std::max(wm, watermark);
        auto it = id_of_.find(name);
        if (it != id_of_.end() && it->second < watermark) {
            retire_locked(it->second);
            id_of_.erase(it);
            ++n;
        }
    }
    return n;
}

// ---- read path ---------------------------------------------------------------------------

std::optional<PointView> Collection::get(const std::string& id, bool with_vector) const {
    std::shared_lock st(state_mu_);
    auto it = id_of_.find(id);
    if (it == id_of_.end()) return std::nullopt;
    PointView v;
    v.id = id;
    if (const Json* m = meta_->get(it->second)) v.metadata = *m;
    if (with_vector) v.vector = hnsw_->get_vector(it->second);
    return v;
}

SearchResult Collection::search(const SearchRequest& req) const {
    if (!req.vector && !req.text) throw BadRequest("a search needs \"vector\", \"text\" or both");
    if (req.k == 0 || req.k > 10000) throw BadRequest("\"k\" must be between 1 and 10000");
    if (req.vector && req.vector->size() != cfg_.dim) {
        throw BadRequest("vector has " + std::to_string(req.vector->size()) + " dims, collection expects " +
                         std::to_string(cfg_.dim));
    }
    if (req.vector) {
        for (float x : *req.vector) {
            if (!std::isfinite(x)) throw BadRequest("vector contains NaN or infinity");
        }
    }
    auto check_deadline = [&] {
        if (req.deadline && std::chrono::steady_clock::now() > *req.deadline) {
            throw Timeout("search did not finish within its time limit");
        }
    };
    check_deadline();

    std::shared_lock st(state_mu_);

    // 1. Filter -> bitmap of allowed ids (only live points are ever in the metadata store).
    std::optional<Bitmap> bits;
    if (!req.filter.is_null() && !(req.filter.is_object() && req.filter.empty())) {
        bits = meta_->evaluate(parse_filter(req.filter));
    }
    const Filter live = [this](Id id) { return id < name_of_.size() && !name_of_[id].empty(); };
    Filter in_bits;
    if (bits) in_bits = [b = &*bits](Id id) { return b->contains(id); };

    const bool hybrid = req.vector && req.text;
    const std::size_t cand = hybrid ? req.k * opts_.planner.hybrid_candidates : req.k;
    std::vector<std::string> plan;
    std::vector<ScoredId> vres, tres;

    // 2. Vector side: pick brute force or the graph.
    if (req.vector) {
        std::vector<Hit> hits;
        if (bits && bits->isEmpty()) {
            plan.push_back("empty");
        } else if (bits) {
            const double total = std::max<double>(1.0, double(meta_->size()));
            const auto matching = static_cast<std::size_t>(bits->cardinality());
            const double sel = double(matching) / total;
            if (matching <= opts_.planner.brute_force_max || sel < opts_.planner.brute_force_selectivity) {
                std::vector<Id> ids(matching);
                bits->toUint32Array(ids.data());
                hits = hnsw_->brute_force_ids(*req.vector, ids, cand);
                plan.push_back("brute_force");
            } else {
                // A selective filter rejects most nodes on the walk, so widen the beam.
                std::size_t ef = req.ef ? req.ef : cfg_.hnsw.ef_search;
                ef = std::max(ef, static_cast<std::size_t>(std::ceil(double(cand) / sel)));
                ef = std::max(std::min(ef, opts_.planner.max_ef), cand);
                hits = hnsw_->search(*req.vector, cand, ef, &in_bits);
                plan.push_back("hnsw_filtered");
            }
        } else {
            hits = hnsw_->search(*req.vector, cand, req.ef, &live);
            plan.push_back("hnsw");
        }
        vres.reserve(hits.size());
        for (const auto& h : hits) {
            const float score = cfg_.metric == Metric::Cosine ? 1.0f - h.distance : -h.distance;
            vres.push_back({h.id, score});
        }
    }
    check_deadline();

    // 3. Keyword side.
    if (req.text) {
        tres = text_->search(*req.text, cand, bits ? &in_bits : nullptr);
        plan.push_back("bm25");
    }

    // 4. Fuse.
    std::vector<ScoredId> best;
    if (hybrid) {
        if (req.fusion.type == FusionType::Rrf) {
            best = rrf_fuse({vres, tres}, req.fusion.rrf_k, req.k);
            plan.push_back("rrf");
        } else {
            best = weighted_fuse(vres, tres, req.fusion.alpha, req.k);
            plan.push_back("weighted");
        }
    } else {
        best = req.vector ? std::move(vres) : std::move(tres);
        if (best.size() > req.k) best.resize(req.k);
    }

    SearchResult out;
    for (std::size_t i = 0; i < plan.size(); ++i) out.plan += (i ? "+" : "") + plan[i];
    out.hits.reserve(best.size());
    for (const auto& b : best) {
        if (!live(b.id)) continue;
        SearchHit h;
        h.id = name_of_[b.id];
        h.score = b.score;
        if (req.with_metadata) {
            if (const Json* m = meta_->get(b.id)) h.metadata = *m;
        }
        if (req.with_vector) h.vector = hnsw_->get_vector(b.id);
        out.hits.push_back(std::move(h));
    }
    return out;
}

// ---- snapshots and stats ------------------------------------------------------------------

Lsn Collection::snapshot() {
    std::lock_guard one(snapshot_mu_);
    Lsn lsn;
    {
        std::unique_lock w(write_mu_);  // no write is half-applied while we hold this
        check_ok();
        lsn = wal_->last_lsn();
        wal_->sync();
        {
            std::shared_lock st(state_mu_);
            write_snapshot(dir_, lsn,
                           {{"graph.bin", [&](std::ostream& o) { hnsw_->save(o); }},
                            {"text.bin", [&](std::ostream& o) { text_->save(o); }},
                            {"meta.bin", [&](std::ostream& o) { meta_->save(o); }},
                            {"ids.bin", [&](std::ostream& o) {
                                 const std::uint64_t n = hnsw_->size();
                                 bytes::write_pod(o, n);
                                 for (std::uint64_t i = 0; i < n; ++i) {
                                     const std::string empty;
                                     const std::string& s = i < name_of_.size() ? name_of_[i] : empty;
                                     bytes::write_pod(o, static_cast<std::uint32_t>(s.size()));
                                     o.write(s.data(), static_cast<std::streamsize>(s.size()));
                                 }
                             }}});
        }
        {
            // No write is in flight, so every future Id is above every watermark.
            std::unique_lock st(state_mu_);
            deleted_below_.clear();
        }
        wal_->rotate();
    }
    ops_since_snapshot_ = 0;
    last_snapshot_lsn_ = lsn;
    prune_snapshots(dir_, std::max<std::size_t>(opts_.keep_snapshots, 1));
    const auto kept = list_snapshots(dir_);
    if (!kept.empty()) wal_->truncate_through(kept.back().lsn);
    return lsn;
}

void Collection::maybe_auto_snapshot() {
    if (opts_.snapshot_every_ops == 0 || ops_since_snapshot_.load() < opts_.snapshot_every_ops) return;
    {
        std::unique_lock busy(snapshot_mu_, std::try_to_lock);
        if (!busy) return;  // another thread is already on it
    }
    try {
        snapshot();
    } catch (...) {
        // The write itself is safe in the WAL; a failed background snapshot is retried later.
    }
}

CollectionStats Collection::stats() const {
    std::shared_lock st(state_mu_);
    CollectionStats s;
    s.points = id_of_.size();
    s.graph_nodes = hnsw_->size();
    s.deleted = hnsw_->deleted_count();
    s.text_docs = text_->doc_count();
    // Estimate: vectors + layer-0 links + per-node overhead (exact counting would race inserts).
    s.memory_bytes = s.graph_nodes * (cfg_.dim * sizeof(float) + cfg_.hnsw.m0 * sizeof(Id) + 96);
    s.last_lsn = wal_->last_lsn();
    s.last_snapshot_lsn = last_snapshot_lsn_.load();
    return s;
}

}  // namespace hve
