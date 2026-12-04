#pragma once

#include <cstdint>
#include <functional>
#include <istream>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "hve/textindex/tokenizer.hpp"
#include "hve/vecore/distance.hpp"

namespace hve {

struct Bm25Params {
    float k1 = 1.2f;  // how fast repeated terms stop adding score
    float b = 0.75f;  // how much long documents are penalised (0 = not at all, 1 = fully)
};

struct ScoredId {
    Id id;
    float score;  // higher is better
};

// Inverted index with Okapi BM25 ranking.
//
//   score(D, Q) = sum over query terms t of
//       idf(t) * tf(t,D) * (k1 + 1) / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl))
//   idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))      (never negative)
//
// N, df and avgdl only count live (not removed) documents, so scores after a remove are
// exactly the scores of an index that never had that document.
//
// Not internally synchronised: callers use a shared_mutex (many searches or one writer).
class InvertedIndex {
public:
    explicit InvertedIndex(Bm25Params params = {}, TokenizerOptions tok = {});

    // Throws std::invalid_argument if `id` is already present.
    void add_document(Id id, std::string_view text);
    // Returns false if the id is not present.
    bool remove_document(Id id);
    bool contains(Id id) const;

    // Top-k documents for `query`, best first (ties: smaller id first).
    // `filter`, if given, decides which ids may be returned.
    std::vector<ScoredId> search(std::string_view query, std::size_t k,
                                 const std::function<bool(Id)>* filter = nullptr) const;

    // BM25 score of one document (0 if absent). Mainly for tests and debugging.
    float score(std::string_view query, Id id) const;
    // idf of an already-tokenized term (0 if unknown).
    float idf(std::string_view term) const;

    std::size_t doc_count() const { return doc_count_; }
    std::size_t vocab_size() const { return vocab_.size(); }
    double avg_doc_len() const { return doc_count_ ? double(total_len_) / double(doc_count_) : 0.0; }
    std::size_t dead_postings() const { return dead_postings_; }
    const Bm25Params& params() const { return params_; }

    // Drops postings of removed documents. Results do not change.
    void compact();

    void save(std::ostream& out) const;
    static std::unique_ptr<InvertedIndex> load(std::istream& in);

private:
    struct Posting {
        Id doc;
        std::uint32_t tf;
    };
    struct DocInfo {
        std::uint32_t len = 0;           // number of terms (after tokenizing)
        bool live = false;
        std::vector<std::uint32_t> terms;  // distinct term ids, to keep df exact on remove
    };

    float term_score(float idf, std::uint32_t tf, std::uint32_t doc_len, double avgdl) const;
    std::vector<std::uint32_t> query_terms(std::string_view query) const;

    Bm25Params params_;
    TokenizerOptions tok_;
    std::unordered_map<std::string, std::uint32_t> vocab_;
    std::vector<std::string> terms_;                  // term id -> text
    std::vector<std::vector<Posting>> postings_;      // term id -> postings sorted by doc
    std::vector<std::uint32_t> df_;                   // term id -> live docs containing it
    std::vector<DocInfo> docs_;                       // indexed by Id
    std::uint64_t total_len_ = 0;
    std::size_t doc_count_ = 0;
    std::size_t dead_postings_ = 0;
};

}  // namespace hve
