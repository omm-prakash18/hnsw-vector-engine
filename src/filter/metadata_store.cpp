#include "hve/filter/metadata_store.hpp"

#include <cmath>
#include <cstring>

#include "hve/util/bytes.hpp"

namespace hve {

using Op = FilterExpr::Op;

std::string MetadataStore::keyword_key(const std::string& field, const Json& v) {
    // field \0 type-tag value: the type tag keeps "true" (string) and true (bool) apart.
    std::string k = field;
    k.push_back('\0');
    if (v.is_string()) {
        k += 's';
        k += v.get_ref<const std::string&>();
    } else {
        k += v.get<bool>() ? "b1" : "b0";
    }
    return k;
}

void MetadataStore::index_value(Id id, const std::string& field, const Json& v) {
    if (v.is_number()) {
        const double d = v.get<double>();
        if (std::isnan(d)) return;  // NaN never matches anything
        numeric_[field][d].add(id);
    } else {
        keyword_[keyword_key(field, v)].add(id);
    }
}

void MetadataStore::unindex(Id id, const Json& meta) {
    if (!meta.is_object()) return;
    for (auto it = meta.begin(); it != meta.end(); ++it) {
        const std::string& field = it.key();
        auto drop = [&](const Json& v) {
            if (v.is_number()) {
                auto nf = numeric_.find(field);
                if (nf == numeric_.end()) return;
                auto b = nf->second.find(v.get<double>());
                if (b == nf->second.end()) return;
                b->second.remove(id);
                if (b->second.isEmpty()) nf->second.erase(b);
                if (nf->second.empty()) numeric_.erase(nf);
            } else {
                auto kw = keyword_.find(keyword_key(field, v));
                if (kw == keyword_.end()) return;
                kw->second.remove(id);
                if (kw->second.isEmpty()) keyword_.erase(kw);
            }
        };
        if (it->is_array()) {
            for (const auto& x : *it) drop(x);
        } else {
            drop(*it);
        }
        auto ex = exists_.find(field);
        if (ex != exists_.end()) {
            ex->second.remove(id);
            if (ex->second.isEmpty()) exists_.erase(ex);
        }
    }
}

void MetadataStore::set(Id id, const Json& meta) {
    validate_metadata(meta);  // throws before anything changes
    remove(id);
    Json stored = meta.is_null() ? Json::object() : meta;
    for (auto it = stored.begin(); it != stored.end(); ++it) {
        exists_[it.key()].add(id);
        if (it->is_array()) {
            for (const auto& x : *it) index_value(id, it.key(), x);
        } else {
            index_value(id, it.key(), *it);
        }
    }
    docs_[id] = std::move(stored);
    all_.add(id);
}

bool MetadataStore::remove(Id id) {
    auto it = docs_.find(id);
    if (it == docs_.end()) return false;
    unindex(id, it->second);
    docs_.erase(it);
    all_.remove(id);
    return true;
}

const Json* MetadataStore::get(Id id) const {
    auto it = docs_.find(id);
    return it == docs_.end() ? nullptr : &it->second;
}

Bitmap MetadataStore::eq(const std::string& field, const Json& v) const {
    if (v.is_number()) {
        auto nf = numeric_.find(field);
        if (nf == numeric_.end()) return {};
        auto b = nf->second.find(v.get<double>());
        return b == nf->second.end() ? Bitmap{} : b->second;
    }
    auto kw = keyword_.find(keyword_key(field, v));
    return kw == keyword_.end() ? Bitmap{} : kw->second;
}

Bitmap MetadataStore::range(const std::string& field, Op op, double t) const {
    auto nf = numeric_.find(field);
    if (nf == numeric_.end()) return {};
    const auto& m = nf->second;
    std::map<double, Bitmap>::const_iterator lo = m.begin(), hi = m.end();
    switch (op) {
        case Op::Gt: lo = m.upper_bound(t); break;
        case Op::Gte: lo = m.lower_bound(t); break;
        case Op::Lt: hi = m.lower_bound(t); break;
        case Op::Lte: hi = m.upper_bound(t); break;
        default: break;
    }
    std::vector<const Bitmap*> parts;
    for (auto it = lo; it != hi; ++it) parts.push_back(&it->second);
    if (parts.empty()) return {};
    return Bitmap::fastunion(parts.size(), parts.data());
}

Bitmap MetadataStore::evaluate(const FilterExpr& f) const {
    switch (f.op) {
        case Op::True:
            return all_;
        case Op::Eq:
            return eq(f.field, f.value);
        case Op::Ne:
            return all_ - eq(f.field, f.value);
        case Op::Gt:
        case Op::Gte:
        case Op::Lt:
        case Op::Lte:
            return range(f.field, f.op, f.value.get<double>());
        case Op::In:
        case Op::Nin: {
            Bitmap u;
            for (const auto& v : f.value) u |= eq(f.field, v);
            return f.op == Op::In ? u : all_ - u;
        }
        case Op::Exists: {
            auto ex = exists_.find(f.field);
            Bitmap has = ex == exists_.end() ? Bitmap{} : ex->second;
            return f.value.get<bool>() ? has : all_ - has;
        }
        case Op::And: {
            Bitmap acc = evaluate(f.children.front());
            for (std::size_t i = 1; i < f.children.size() && !acc.isEmpty(); ++i) acc &= evaluate(f.children[i]);
            return acc;
        }
        case Op::Or: {
            Bitmap acc;
            for (const auto& c : f.children) acc |= evaluate(c);
            return acc;
        }
        case Op::Not:
            return all_ - evaluate(f.children.front());
    }
    return {};
}

double MetadataStore::selectivity(const FilterExpr& f) const {
    const auto total = all_.cardinality();
    if (total == 0) return 1.0;
    return double(evaluate(f).cardinality()) / double(total);
}

std::function<bool(Id)> MetadataStore::as_filter(const FilterExpr& f) const {
    auto bits = std::make_shared<const Bitmap>(evaluate(f));
    return [bits](Id id) { return bits->contains(id); };
}

// ---- persistence -------------------------------------------------------------------------
//   magic "HVEMETA\x01" | u64 count | per doc: u32 id, u32 len, JSON text
// The indexes are rebuilt on load.

namespace {
constexpr char kMagic[8] = {'H', 'V', 'E', 'M', 'E', 'T', 'A', '\x01'};
}

void MetadataStore::save(std::ostream& out) const {
    using bytes::write_pod;
    out.write(kMagic, sizeof(kMagic));
    write_pod(out, static_cast<std::uint64_t>(docs_.size()));
    for (const auto& [id, meta] : docs_) {
        const std::string s = meta.dump();
        write_pod(out, id);
        write_pod(out, static_cast<std::uint32_t>(s.size()));
        out.write(s.data(), static_cast<std::streamsize>(s.size()));
    }
    if (!out) throw std::runtime_error("failed to write metadata");
}

std::unique_ptr<MetadataStore> MetadataStore::load(std::istream& in) {
    using bytes::read_pod;
    char magic[sizeof(kMagic)];
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) throw std::runtime_error("corrupt metadata: bad magic");
    auto store = std::make_unique<MetadataStore>();
    const auto n = read_pod<std::uint64_t>(in);
    for (std::uint64_t i = 0; i < n; ++i) {
        const Id id = read_pod<Id>(in);
        const auto len = read_pod<std::uint32_t>(in);
        std::string s(len, '\0');
        in.read(s.data(), len);
        if (!in) throw std::runtime_error("corrupt metadata: truncated");
        Json meta = Json::parse(s, nullptr, /*allow_exceptions=*/false);
        if (meta.is_discarded()) throw std::runtime_error("corrupt metadata: bad JSON for id " + std::to_string(id));
        store->set(id, meta);
    }
    return store;
}

}  // namespace hve
