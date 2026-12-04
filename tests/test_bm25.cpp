#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <sstream>

#include "hve/textindex/inverted_index.hpp"

using namespace hve;

namespace {

// Straightforward BM25 written from the formula, used as the reference.
struct ReferenceBm25 {
    std::map<Id, std::vector<std::string>> docs;  // tokenized
    double k1 = 1.2, b = 0.75;

    double score(const std::vector<std::string>& query, Id id) const {
        const double n = double(docs.size());
        double total = 0;
        for (const auto& [_, toks] : docs) total += double(toks.size());
        const double avgdl = total / n;
        const auto& doc = docs.at(id);
        double s = 0;
        for (const auto& q : query) {
            double df = 0;
            for (const auto& [_, toks] : docs) df += std::count(toks.begin(), toks.end(), q) > 0;
            if (df == 0) continue;
            const double idf = std::log(1.0 + (n - df + 0.5) / (df + 0.5));
            const double tf = double(std::count(doc.begin(), doc.end(), q));
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * double(doc.size()) / avgdl));
        }
        return s;
    }
};

const std::vector<std::string> kWords = {"vector", "graph", "search", "index", "query", "neighbor",
                                         "distance", "cosine", "recall", "latency", "memory", "disk",
                                         "filter", "token", "score", "rank", "hybrid", "fusion"};

std::string random_doc(std::mt19937& rng) {
    std::uniform_int_distribution<std::size_t> len(1, 30), w(0, kWords.size() - 1);
    std::string s;
    const auto n = len(rng);
    for (std::size_t i = 0; i < n; ++i) s += kWords[w(rng)] + " ";
    return s;
}

}  // namespace

TEST(Bm25, MatchesReferenceOnRandomCorpus) {
    std::mt19937 rng(1);
    InvertedIndex idx;
    ReferenceBm25 ref;
    for (Id id = 0; id < 300; ++id) {
        const auto text = random_doc(rng);
        idx.add_document(id, text);
        ref.docs[id] = tokenize(text);
    }
    for (int q = 0; q < 40; ++q) {
        const std::string query = kWords[q % kWords.size()] + " " + kWords[(q * 7 + 3) % kWords.size()];
        const auto qt = tokenize(query);
        for (Id id = 0; id < 300; id += 7) {
            EXPECT_NEAR(idx.score(query, id), ref.score(qt, id), 1e-4) << query << " doc " << id;
        }
        // search() returns the same top documents as ranking every doc with the reference.
        std::vector<std::pair<double, Id>> all;
        for (Id id = 0; id < 300; ++id) all.push_back({ref.score(qt, id), id});
        std::sort(all.begin(), all.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        const auto hits = idx.search(query, 10);
        ASSERT_EQ(hits.size(), 10u);
        for (std::size_t i = 0; i < hits.size(); ++i) EXPECT_NEAR(hits[i].score, all[i].first, 1e-4);
    }
}

TEST(Bm25, RanksTheObviousWinnerFirst) {
    InvertedIndex idx;
    idx.add_document(0, "HNSW is a graph index for approximate nearest neighbor search");
    idx.add_document(1, "BM25 ranks documents by keyword relevance");
    idx.add_document(2, "Cooking pasta takes about ten minutes");
    idx.add_document(3, "Graph databases store nodes and edges");

    auto hits = idx.search("nearest neighbor graph search", 4);
    ASSERT_GE(hits.size(), 2u);
    EXPECT_EQ(hits[0].id, 0u);
    EXPECT_EQ(hits[1].id, 3u);
    for (const auto& h : hits) EXPECT_NE(h.id, 2u);  // shares no terms

    EXPECT_TRUE(idx.search("pasta", 5).size() == 1);
    EXPECT_TRUE(idx.search("unknownword", 5).empty());
    EXPECT_TRUE(idx.search("the and of", 5).empty());  // only stop words
    EXPECT_TRUE(idx.search("graph", 0).empty());
}

TEST(Bm25, RareTermsWeighMore) {
    InvertedIndex idx;
    for (Id i = 0; i < 20; ++i) idx.add_document(i, i == 0 ? "common rare" : "common");
    EXPECT_GT(idx.idf("rare"), idx.idf("common"));
    EXPECT_GE(idx.idf("common"), 0.0f);  // never negative, even for a term in every doc
    EXPECT_EQ(idx.idf("missing"), 0.0f);
}

TEST(Bm25, LongerDocumentsArePenalised) {
    InvertedIndex idx;
    idx.add_document(0, "graph");
    idx.add_document(1, "graph memory disk latency recall filter token");
    EXPECT_GT(idx.score("graph", 0), idx.score("graph", 1));
}

TEST(Bm25, RemoveGivesExactlyTheScoresOfAnIndexWithoutTheDocument) {
    std::mt19937 rng(2);
    std::vector<std::string> texts;
    for (int i = 0; i < 100; ++i) texts.push_back(random_doc(rng));

    InvertedIndex with, without;
    for (Id id = 0; id < 100; ++id) {
        with.add_document(id, texts[id]);
        if (id % 5 != 0) without.add_document(id, texts[id]);
    }
    for (Id id = 0; id < 100; id += 5) EXPECT_TRUE(with.remove_document(id));
    EXPECT_FALSE(with.remove_document(0));
    EXPECT_EQ(with.doc_count(), without.doc_count());
    EXPECT_GT(with.dead_postings(), 0u);

    for (const auto& q : {"graph search", "vector index recall", "hybrid fusion rank"}) {
        const auto a = with.search(q, 20), b = without.search(q, 20);
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            EXPECT_EQ(a[i].id, b[i].id);
            EXPECT_FLOAT_EQ(a[i].score, b[i].score);
            EXPECT_NE(a[i].id % 5, 0u);
        }
    }

    with.compact();
    EXPECT_EQ(with.dead_postings(), 0u);
    const auto a = with.search("graph search", 20), b = without.search("graph search", 20);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) EXPECT_EQ(a[i].id, b[i].id);
}

TEST(Bm25, ReAddAfterRemoveUsesNewText) {
    InvertedIndex idx;
    idx.add_document(7, "graph graph graph");
    EXPECT_THROW(idx.add_document(7, "again"), std::invalid_argument);
    idx.remove_document(7);
    idx.add_document(7, "pasta");
    EXPECT_TRUE(idx.search("graph", 5).empty());
    ASSERT_EQ(idx.search("pasta", 5).size(), 1u);
    EXPECT_EQ(idx.dead_postings(), 0u);
}

TEST(Bm25, OutOfOrderIdsAndFilter) {
    InvertedIndex idx;
    for (Id id : {50u, 3u, 20u, 1u, 99u}) idx.add_document(id, "vector search");
    std::function<bool(Id)> odd = [](Id id) { return id % 2 == 1; };
    const auto hits = idx.search("vector", 10, &odd);
    ASSERT_EQ(hits.size(), 3u);
    // Equal scores: smaller id first.
    EXPECT_EQ(hits[0].id, 1u);
    EXPECT_EQ(hits[1].id, 3u);
    EXPECT_EQ(hits[2].id, 99u);
}

TEST(Bm25, SaveLoadRoundTrip) {
    std::mt19937 rng(3);
    InvertedIndex a(Bm25Params{1.5f, 0.6f});
    for (Id id = 0; id < 200; ++id) a.add_document(id, random_doc(rng));
    for (Id id = 0; id < 200; id += 9) a.remove_document(id);

    std::stringstream buf;
    a.save(buf);
    auto b = InvertedIndex::load(buf);
    EXPECT_EQ(b->doc_count(), a.doc_count());
    EXPECT_EQ(b->params().k1, 1.5f);
    for (const auto& q : {"graph search", "token score", "memory disk latency"}) {
        const auto ra = a.search(q, 15), rb = b->search(q, 15);
        ASSERT_EQ(ra.size(), rb.size());
        for (std::size_t i = 0; i < ra.size(); ++i) {
            EXPECT_EQ(ra[i].id, rb[i].id);
            EXPECT_FLOAT_EQ(ra[i].score, rb[i].score);
        }
    }
    std::stringstream junk("not an index");
    EXPECT_THROW(InvertedIndex::load(junk), std::runtime_error);
}
