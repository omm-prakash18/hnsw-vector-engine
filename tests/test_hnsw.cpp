#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <thread>
#include <unordered_set>
#include <vector>

#include "hve/hnsw/hnsw.hpp"

using namespace hve;

namespace {

std::vector<std::vector<float>> uniform_data(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<std::vector<float>> out(n, std::vector<float>(dim));
    for (auto& v : out)
        for (auto& x : v) x = u(rng);
    return out;
}

// Gaussian blobs: the kind of data where the neighbour heuristic matters.
std::vector<std::vector<float>> clustered_data(std::size_t n, std::size_t dim, std::size_t clusters,
                                               unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-10.0f, 10.0f);
    std::normal_distribution<float> g(0.0f, 0.5f);
    std::vector<std::vector<float>> centers(clusters, std::vector<float>(dim));
    for (auto& c : centers)
        for (auto& x : c) x = u(rng);
    std::vector<std::vector<float>> out(n, std::vector<float>(dim));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t d = 0; d < dim; ++d) out[i][d] = centers[i % clusters][d] + g(rng);
    return out;
}

double recall_at_k(const Hnsw& index, const std::vector<std::vector<float>>& queries, std::size_t k,
                   std::size_t ef, const Filter* filter = nullptr) {
    std::size_t found = 0, total = 0;
    for (const auto& q : queries) {
        auto truth = index.brute_force(q, k, filter);
        auto got = index.search(q, k, ef, filter);
        std::unordered_set<Id> t;
        for (const auto& h : truth) t.insert(h.id);
        for (const auto& h : got) found += t.count(h.id);
        total += truth.size();
    }
    return total == 0 ? 1.0 : double(found) / double(total);
}

}  // namespace

TEST(Hnsw, EmptyIndexReturnsNothing) {
    Hnsw index(8, Metric::L2);
    std::vector<float> q(8, 0.0f);
    EXPECT_TRUE(index.search(q, 5).empty());
    EXPECT_EQ(index.size(), 0u);
    EXPECT_EQ(index.max_level(), -1);
}

TEST(Hnsw, SingleElement) {
    Hnsw index(3, Metric::L2);
    std::vector<float> v{1, 2, 3};
    EXPECT_EQ(index.insert(v), 0u);
    auto hits = index.search(v, 5);
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits[0].id, 0u);
    EXPECT_FLOAT_EQ(hits[0].distance, 0.0f);
}

TEST(Hnsw, WrongDimensionThrows) {
    Hnsw index(4, Metric::L2);
    std::vector<float> bad(3, 0.0f);
    EXPECT_THROW(index.insert(bad), std::invalid_argument);
    EXPECT_THROW(index.search(bad, 1), std::invalid_argument);
}

TEST(Hnsw, ResultsAreSortedAndFindExactMatch) {
    auto data = uniform_data(2000, 16, 1);
    Hnsw index(16, Metric::L2);
    for (auto& v : data) index.insert(v);
    for (Id i = 0; i < 50; ++i) {
        auto hits = index.search(data[i], 10);
        ASSERT_EQ(hits.size(), 10u);
        EXPECT_EQ(hits[0].id, i);
        for (std::size_t j = 1; j < hits.size(); ++j) EXPECT_LE(hits[j - 1].distance, hits[j].distance);
    }
}

TEST(Hnsw, RecallOnUniformData) {
    const std::size_t dim = 32;
    auto data = uniform_data(10000, dim, 2);
    auto queries = uniform_data(200, dim, 99);
    Hnsw index(dim, Metric::L2);
    for (auto& v : data) index.insert(v);

    EXPECT_EQ(index.check_invariants(), "");
    const double r = recall_at_k(index, queries, 10, 64);
    std::printf("recall@10 uniform (ef=64): %.4f\n", r);
    EXPECT_GE(r, 0.95);
    EXPECT_GE(recall_at_k(index, queries, 10, 256), r);  // wider beam is never worse here
}

TEST(Hnsw, RecallOnClusteredData) {
    const std::size_t dim = 24;
    auto data = clustered_data(10000, dim, 50, 4);
    auto queries = clustered_data(200, dim, 50, 4);  // same centres, fresh noise
    Hnsw index(dim, Metric::L2);
    for (auto& v : data) index.insert(v);
    EXPECT_EQ(index.check_invariants(), "");
    const double r = recall_at_k(index, queries, 10, 64);
    std::printf("recall@10 clustered (ef=64): %.4f\n", r);
    EXPECT_GE(r, 0.95);
}

TEST(Hnsw, ConcurrentInsertKeepsRecall) {
    const std::size_t dim = 32, n = 10000, threads = 8;
    auto data = uniform_data(n, dim, 5);
    auto queries = uniform_data(200, dim, 6);
    Hnsw index(dim, Metric::L2, {}, 64);  // small start capacity forces many grows under load

    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            for (std::size_t i = t; i < n; i += threads) index.insert(data[i]);
        });
    }
    // A reader thread searching while the writers run.
    std::atomic<bool> stop{false};
    std::thread reader([&] {
        while (!stop.load()) (void)index.search(queries[0], 10);
    });
    for (auto& th : pool) th.join();
    stop = true;
    reader.join();

    EXPECT_EQ(index.size(), n);
    EXPECT_EQ(index.check_invariants(), "");
    const double r = recall_at_k(index, queries, 10, 64);
    std::printf("recall@10 concurrent insert (ef=64): %.4f\n", r);
    EXPECT_GE(r, 0.95);
}

TEST(Hnsw, DeletedIdsAreNeverReturned) {
    auto data = uniform_data(3000, 16, 7);
    Hnsw index(16, Metric::L2);
    for (auto& v : data) index.insert(v);
    for (Id i = 0; i < 3000; i += 3) EXPECT_TRUE(index.mark_deleted(i));
    EXPECT_FALSE(index.mark_deleted(0));  // already deleted
    EXPECT_FALSE(index.mark_deleted(999999));
    EXPECT_EQ(index.deleted_count(), 1000u);

    auto queries = uniform_data(100, 16, 8);
    for (const auto& q : queries) {
        for (const auto& h : index.search(q, 10)) EXPECT_NE(h.id % 3, 0u);
    }
    EXPECT_GE(recall_at_k(index, queries, 10, 64), 0.95);
}

TEST(Hnsw, FilterIsRespectedAndRecallHolds) {
    auto data = uniform_data(5000, 16, 9);
    Hnsw index(16, Metric::L2);
    for (auto& v : data) index.insert(v);
    Filter even = [](Id id) { return id % 2 == 0; };

    auto queries = uniform_data(100, 16, 10);
    for (const auto& q : queries) {
        auto hits = index.search(q, 10, 64, &even);
        EXPECT_EQ(hits.size(), 10u);
        for (const auto& h : hits) EXPECT_EQ(h.id % 2, 0u);
    }
    EXPECT_GE(recall_at_k(index, queries, 10, 64, &even), 0.95);
}

TEST(Hnsw, CosineIgnoresVectorLength) {
    auto data = uniform_data(1000, 8, 11);
    Hnsw index(8, Metric::Cosine);
    for (auto& v : data) index.insert(v);
    std::vector<float> scaled = data[42];
    for (auto& x : scaled) x *= 37.5f;
    auto hits = index.search(scaled, 1);
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits[0].id, 42u);
    EXPECT_NEAR(hits[0].distance, 0.0f, 1e-5f);
}

TEST(Hnsw, DotMetricFindsLargestInnerProduct) {
    auto data = uniform_data(2000, 8, 12);
    Hnsw index(8, Metric::Dot);
    for (auto& v : data) index.insert(v);
    auto queries = uniform_data(50, 8, 13);
    EXPECT_GE(recall_at_k(index, queries, 10, 128), 0.9);
}

TEST(Hnsw, KeepPrunedFillsLinks) {
    HnswParams p;
    p.keep_pruned = true;
    auto data = clustered_data(3000, 16, 10, 14);
    Hnsw index(16, Metric::L2, p);
    for (auto& v : data) index.insert(v);
    EXPECT_EQ(index.check_invariants(), "");
    EXPECT_GE(recall_at_k(index, clustered_data(100, 16, 10, 14), 10, 64), 0.95);
}

TEST(Hnsw, LevelsFollowExpectedDistribution) {
    auto data = uniform_data(20000, 4, 15);
    Hnsw index(4, Metric::L2);
    for (auto& v : data) index.insert(v);
    std::size_t above0 = 0;
    for (Id i = 0; i < 20000; ++i) above0 += index.level_of(i) > 0;
    // With m = 16 about 1/16 of nodes reach layer 1.
    const double frac = double(above0) / 20000.0;
    EXPECT_NEAR(frac, 1.0 / 16.0, 0.01);
    EXPECT_GE(index.max_level(), 2);
}

TEST(Hnsw, SameSeedGivesSameGraph) {
    auto data = uniform_data(1000, 8, 16);
    Hnsw a(8, Metric::L2), b(8, Metric::L2);
    for (auto& v : data) {
        a.insert(v);
        b.insert(v);
    }
    for (Id i = 0; i < 1000; i += 37) EXPECT_EQ(a.neighbors(i, 0), b.neighbors(i, 0));
}
