#include "hve/textindex/inverted_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "hve/util/bytes.hpp"

namespace hve {

InvertedIndex::InvertedIndex(Bm25Params params, TokenizerOptions tok) : params_(params), tok_(tok) {
    if (params_.k1 < 0 || params_.b < 0 || params_.b > 1) throw std::invalid_argument("bad BM25 parameters");
}

bool InvertedIndex::contains(Id id) const { return id < docs_.size() && docs_[id].live; }

void InvertedIndex::add_document(Id id, std::string_view text) {
    if (contains(id)) throw std::invalid_argument("document " + std::to_string(id) + " is already indexed");
    if (id >= docs_.size()) docs_.resize(static_cast<std::size_t>(id) + 1);

    // Count term frequencies.
    std::unordered_map<std::uint32_t, std::uint32_t> tf;
    const auto tokens = tokenize(text, tok_);
    for (const auto& t : tokens) {
        auto [it, inserted] = vocab_.try_emplace(t, static_cast<std::uint32_t>(terms_.size()));
        if (inserted) {
            terms_.push_back(t);
            postings_.emplace_back();
            df_.push_back(0);
        }
        ++tf[it->second];
    }

    DocInfo& d = docs_[id];
    if (!d.terms.empty()) {
        // Re-adding a removed id: its old postings must go first so tf is not mixed up.
        for (std::uint32_t term : d.terms) {
            auto& pl = postings_[term];
            auto pos = std::lower_bound(pl.begin(), pl.end(), id,
                                        [](const Posting& p, Id v) { return p.doc < v; });
            if (pos != pl.end() && pos->doc == id) {
                pl.erase(pos);
                --dead_postings_;
            }
        }
    }
    d.live = true;
    d.len = static_cast<std::uint32_t>(tokens.size());
    d.terms.clear();
    d.terms.reserve(tf.size());
    for (const auto& [term, count] : tf) {
        d.terms.push_back(term);
        ++df_[term];
        auto& pl = postings_[term];
        if (pl.empty() || pl.back().doc < id) {
            pl.push_back({id, count});  // the common case: ids arrive in order
        } else {
            auto pos = std::lower_bound(pl.begin(), pl.end(), id,
                                        [](const Posting& p, Id v) { return p.doc < v; });
            pl.insert(pos, {id, count});
        }
    }
    std::sort(d.terms.begin(), d.terms.end());
    total_len_ += d.len;
    ++doc_count_;
}

bool InvertedIndex::remove_document(Id id) {
    if (!contains(id)) return false;
    DocInfo& d = docs_[id];
    d.live = false;
    for (std::uint32_t term : d.terms) --df_[term];
    dead_postings_ += d.terms.size();
    total_len_ -= d.len;
    --doc_count_;
    return true;  // d.terms is kept so compact() / re-add can find the postings
}

float InvertedIndex::idf(std::string_view term) const {
    auto it = vocab_.find(std::string(term));
    if (it == vocab_.end()) return 0.0f;
    const double n = static_cast<double>(doc_count_);
    const double df = static_cast<double>(df_[it->second]);
    return static_cast<float>(std::log(1.0 + (n - df + 0.5) / (df + 0.5)));
}

float InvertedIndex::term_score(float idf, std::uint32_t tf, std::uint32_t doc_len, double avgdl) const {
    const double k1 = params_.k1, b = params_.b;
    const double norm = avgdl > 0 ? double(doc_len) / avgdl : 0.0;
    const double t = double(tf);
    return static_cast<float>(idf * t * (k1 + 1.0) / (t + k1 * (1.0 - b + b * norm)));
}

std::vector<std::uint32_t> InvertedIndex::query_terms(std::string_view query) const {
    std::vector<std::uint32_t> out;
    for (const auto& t : tokenize(query, tok_)) {
        auto it = vocab_.find(t);
        if (it != vocab_.end()) out.push_back(it->second);  // repeated query terms count again
    }
    return out;
}

std::vector<ScoredId> InvertedIndex::search(std::string_view query, std::size_t k,
                                            const std::function<bool(Id)>* filter) const {
    if (k == 0 || doc_count_ == 0) return {};
    const auto qterms = query_terms(query);
    if (qterms.empty()) return {};
    const double avgdl = avg_doc_len();

    // Term-at-a-time: walk each posting list once and add into an accumulator.
    std::unordered_map<Id, float> acc;
    for (std::uint32_t term : qterms) {
        if (df_[term] == 0) continue;
        const float w = idf(terms_[term]);
        for (const Posting& p : postings_[term]) {
            const DocInfo& d = docs_[p.doc];
            if (!d.live) continue;
            acc[p.doc] += term_score(w, p.tf, d.len, avgdl);
        }
    }

    std::vector<ScoredId> hits;
    hits.reserve(acc.size());
    for (const auto& [id, s] : acc) {
        if (filter && !(*filter)(id)) continue;
        hits.push_back({id, s});
    }
    auto better = [](const ScoredId& a, const ScoredId& b) {
        return a.score != b.score ? a.score > b.score : a.id < b.id;
    };
    const std::size_t take = std::min(k, hits.size());
    std::partial_sort(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(take), hits.end(), better);
    hits.resize(take);
    return hits;
}

float InvertedIndex::score(std::string_view query, Id id) const {
    if (!contains(id)) return 0.0f;
    const double avgdl = avg_doc_len();
    float s = 0;
    for (std::uint32_t term : query_terms(query)) {
        const auto& pl = postings_[term];
        auto pos = std::lower_bound(pl.begin(), pl.end(), id,
                                    [](const Posting& p, Id v) { return p.doc < v; });
        if (pos != pl.end() && pos->doc == id) s += term_score(idf(terms_[term]), pos->tf, docs_[id].len, avgdl);
    }
    return s;
}

void InvertedIndex::compact() {
    for (auto& pl : postings_) {
        std::erase_if(pl, [&](const Posting& p) { return !docs_[p.doc].live; });
    }
    for (auto& d : docs_) {
        if (!d.live) d.terms.clear();
    }
    dead_postings_ = 0;
}

// ---- persistence -------------------------------------------------------------------------
//   magic "HVEBM25\x01" | f32 k1 | f32 b | tokenizer flags
//   u64 term count | per term: u32 len, bytes, u32 posting count, (u32 doc, u32 tf)*
//   u64 doc slots  | per slot: u8 live, u32 len
// df, terms-per-doc and totals are rebuilt on load. Removed documents are not saved.

namespace {
constexpr char kMagic[8] = {'H', 'V', 'E', 'B', 'M', '2', '5', '\x01'};
}

void InvertedIndex::save(std::ostream& out) const {
    using bytes::write_pod;
    out.write(kMagic, sizeof(kMagic));
    write_pod(out, params_.k1);
    write_pod(out, params_.b);
    write_pod(out, static_cast<std::uint8_t>(tok_.lowercase));
    write_pod(out, static_cast<std::uint8_t>(tok_.remove_stopwords));
    write_pod(out, static_cast<std::uint8_t>(tok_.stem));
    write_pod(out, static_cast<std::uint64_t>(tok_.min_len));
    write_pod(out, static_cast<std::uint64_t>(tok_.max_len));

    write_pod(out, static_cast<std::uint64_t>(terms_.size()));
    for (std::size_t t = 0; t < terms_.size(); ++t) {
        write_pod(out, static_cast<std::uint32_t>(terms_[t].size()));
        out.write(terms_[t].data(), static_cast<std::streamsize>(terms_[t].size()));
        std::uint32_t live = 0;
        for (const auto& p : postings_[t]) live += docs_[p.doc].live;
        write_pod(out, live);
        for (const auto& p : postings_[t]) {
            if (!docs_[p.doc].live) continue;
            write_pod(out, p.doc);
            write_pod(out, p.tf);
        }
    }
    write_pod(out, static_cast<std::uint64_t>(docs_.size()));
    for (const auto& d : docs_) {
        write_pod(out, static_cast<std::uint8_t>(d.live));
        write_pod(out, d.live ? d.len : 0u);
    }
    if (!out) throw std::runtime_error("failed to write text index");
}

std::unique_ptr<InvertedIndex> InvertedIndex::load(std::istream& in) {
    using bytes::read_pod;
    auto corrupt = [](const char* why) { return std::runtime_error(std::string("corrupt text index: ") + why); };

    char magic[sizeof(kMagic)];
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) throw corrupt("bad magic");
    Bm25Params p;
    p.k1 = read_pod<float>(in);
    p.b = read_pod<float>(in);
    TokenizerOptions tok;
    tok.lowercase = read_pod<std::uint8_t>(in) != 0;
    tok.remove_stopwords = read_pod<std::uint8_t>(in) != 0;
    tok.stem = read_pod<std::uint8_t>(in) != 0;
    tok.min_len = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
    tok.max_len = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
    auto idx = std::make_unique<InvertedIndex>(p, tok);

    const auto nterms = read_pod<std::uint64_t>(in);
    if (nterms > (1ull << 32)) throw corrupt("bad term count");
    idx->terms_.resize(static_cast<std::size_t>(nterms));
    idx->postings_.resize(static_cast<std::size_t>(nterms));
    idx->df_.assign(static_cast<std::size_t>(nterms), 0);
    for (std::size_t t = 0; t < nterms; ++t) {
        const auto len = read_pod<std::uint32_t>(in);
        if (len > (1u << 16)) throw corrupt("term too long");
        idx->terms_[t].resize(len);
        in.read(idx->terms_[t].data(), len);
        if (!idx->vocab_.emplace(idx->terms_[t], static_cast<std::uint32_t>(t)).second) throw corrupt("duplicate term");
        const auto np = read_pod<std::uint32_t>(in);
        auto& pl = idx->postings_[t];
        pl.resize(np);
        for (auto& post : pl) {
            post.doc = read_pod<Id>(in);
            post.tf = read_pod<std::uint32_t>(in);
        }
        for (std::size_t i = 1; i < pl.size(); ++i) {
            if (pl[i - 1].doc >= pl[i].doc) throw corrupt("postings out of order");
        }
    }
    const auto ndocs = read_pod<std::uint64_t>(in);
    if (ndocs > (1ull << 32)) throw corrupt("bad doc count");
    idx->docs_.resize(static_cast<std::size_t>(ndocs));
    for (auto& d : idx->docs_) {
        d.live = read_pod<std::uint8_t>(in) != 0;
        d.len = read_pod<std::uint32_t>(in);
        if (d.live) {
            idx->total_len_ += d.len;
            ++idx->doc_count_;
        }
    }
    for (std::uint32_t t = 0; t < idx->postings_.size(); ++t) {
        for (const auto& post : idx->postings_[t]) {
            if (post.doc >= idx->docs_.size() || !idx->docs_[post.doc].live) throw corrupt("posting for unknown doc");
            idx->docs_[post.doc].terms.push_back(t);
            ++idx->df_[t];
        }
    }
    return idx;
}

}  // namespace hve
