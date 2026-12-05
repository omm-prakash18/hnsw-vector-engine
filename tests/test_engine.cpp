#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <thread>
#include <vector>

#include "hve/engine/collection_manager.hpp"
#include "hve/engine/errors.hpp"
#include "hve/engine/fusion.hpp"
#include "test_util.hpp"

using namespace hve;
using hve::test::TempDir;
using hve::test::vec_for;

namespace {

constexpr std::size_t kDim = 8;

CollectionConfig cfg(const std::string& name = "c", Metric m = Metric::L2) {
    CollectionConfig c;
    c.name = name;
    c.dim = kDim;
    c.metric = m;
    return c;
}

PointInput point(std::size_t i, Json meta = Json(), Json text = Json()) {
    return PointInput{"p" + std::to_string(i), vec_for(i, kDim), std::move(text), std::move(meta)};
}

bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

}  // namespace

TEST(Engine, UpsertGetSearch) {
    TempDir d;
    auto c = Collection::create(d.path() / "c", cfg());
    std::vector<PointInput> pts;
    for (std::size_t i = 0; i < 100; ++i) pts.push_back(point(i, {{"n", static_cast<int>(i)}}));
    const auto r = c->upsert(std::move(pts));
    EXPECT_EQ(r.upserted, 100u);
    EXPECT_GT(r.lsn, 0u);

    auto p = c->get("p7", true);
    ASSERT_TRUE(p);
    EXPECT_EQ(p->metadata["n"], 7);
    EXPECT_EQ(p->vector, vec_for(7, kDim));
    EXPECT_FALSE(c->get("nope", false));

    SearchRequest q;
    q.vector = vec_for(42, kDim);
    q.k = 5;
    const auto res = c->search(q);
    ASSERT_FALSE(res.hits.empty());
    EXPECT_EQ(res.hits[0].id, "p42");
    EXPECT_TRUE(contains(res.plan, "hnsw"));
    for (std::size_t i = 1; i < res.hits.size(); ++i) EXPECT_GE(res.hits[i - 1].score, res.hits[i].score);
}

TEST(Engine, ReplaceAndDelete) {
    TempDir d;
    auto c = Collection::create(d.path() / "c", cfg());
    c->upsert({point(1, {{"v", 1}})});
    PointInput again = point(2, {{"v", 2}});
    again.id = "p1";  // same id, new vector and metadata
    c->upsert({again});
    EXPECT_EQ(c->get("p1", false)->metadata["v"], 2);
    EXPECT_EQ(c->stats().points, 1u);

    SearchRequest q;
    q.vector = vec_for(2, kDim);
    q.k = 10;
    auto res = c->search(q);
    ASSERT_EQ(res.hits.size(), 1u);
    EXPECT_EQ(res.hits[0].id, "p1");

    EXPECT_EQ(c->remove({"p1", "missing"}), 1u);
    EXPECT_FALSE(c->get("p1", false));
    EXPECT_TRUE(c->search(q).hits.empty());
}

TEST(Engine, RejectsBadInput) {
    TempDir d;
    auto c = Collection::create(d.path() / "c", cfg());
    PointInput bad = point(1);
    bad.vector.pop_back();
    EXPECT_THROW(c->upsert({bad}), std::invalid_argument);
    PointInput badmeta = point(2, Json{{"nested", {{"a", 1}}}});
    EXPECT_THROW(c->upsert({badmeta}), std::invalid_argument);
    EXPECT_EQ(c->stats().points, 0u);
    SearchRequest q;
    q.vector = vec_for(1, kDim);
    q.filter = Json{{"x", {{"$bogus", 1}}}};
    EXPECT_THROW(c->search(q), std::invalid_argument);
}

TEST(Engine, PlannerPaths) {
    TempDir d;
    CollectionOptions o;
    o.planner.brute_force_max = 50;
    auto c = Collection::create(d.path() / "c", cfg(), o);
    std::vector<PointInput> pts;
    for (std::size_t i = 0; i < 1000; ++i) pts.push_back(point(i, {{"g", static_cast<int>(i % 2)}, {"i", static_cast<int>(i)}}));
    c->upsert(std::move(pts));

    SearchRequest q;
    q.vector = vec_for(3, kDim);
    q.k = 5;

    q.filter = Json{{"g", 7}};
    EXPECT_EQ(c->search(q).plan, "empty");
    EXPECT_TRUE(c->search(q).hits.empty());

    q.filter = Json{{"i", {{"$lt", 20}}}};  // 20 matches -> exact scan
    auto r = c->search(q);
    EXPECT_TRUE(contains(r.plan, "brute_force"));
    ASSERT_FALSE(r.hits.empty());
    EXPECT_EQ(r.hits[0].id, "p3");
    for (const auto& h : r.hits) EXPECT_LT(std::stoi(h.id.substr(1)), 20);

    q.filter = Json{{"g", 1}};  // half match -> filtered HNSW
    r = c->search(q);
    EXPECT_TRUE(contains(r.plan, "hnsw_filtered"));
    EXPECT_EQ(r.hits[0].id, "p3");
    for (const auto& h : r.hits) EXPECT_EQ(std::stoi(h.id.substr(1)) % 2, 1);
}

TEST(Engine, KeywordAndHybrid) {
    TempDir d;
    auto c = Collection::create(d.path() / "c", cfg("c", Metric::Cosine));
    c->upsert({point(1, {}, "graphs for nearest neighbour search"), point(2, {}, "a recipe for apple pie"),
               point(3, {}, Json{{"title", "neighbour graphs"}, {"body", "hnsw layers"}})});

    SearchRequest q;
    q.text = "apple pie";
    q.k = 3;
    auto r = c->search(q);
    ASSERT_FALSE(r.hits.empty());
    EXPECT_EQ(r.hits[0].id, "p2");
    EXPECT_TRUE(contains(r.plan, "bm25"));

    q.vector = vec_for(3, kDim);
    q.text = "hnsw";
    r = c->search(q);
    EXPECT_TRUE(contains(r.plan, "rrf"));
    EXPECT_EQ(r.hits[0].id, "p3");  // best on both sides

    q.fusion.type = FusionType::Weighted;
    r = c->search(q);
    EXPECT_TRUE(contains(r.plan, "weighted"));
    EXPECT_EQ(r.hits[0].id, "p3");
}

TEST(Engine, Fusion) {
    const std::vector<std::vector<ScoredId>> lists = {{{1, 0.9f}, {2, 0.5f}}, {{2, 3.0f}, {3, 1.0f}}};
    auto f = rrf_fuse(lists, 60, 3);
    ASSERT_EQ(f.size(), 3u);
    EXPECT_EQ(f[0].id, 2u);  // in both lists
}

TEST(Engine, RecoversAfterRestart) {
    TempDir d;
    {
        auto c = Collection::create(d.path() / "c", cfg());
        for (std::size_t i = 0; i < 50; ++i) c->upsert({point(i, {{"i", static_cast<int>(i)}}, "word" + std::to_string(i))});
        c->snapshot();
        for (std::size_t i = 50; i < 80; ++i) c->upsert({point(i, {{"i", static_cast<int>(i)}})});
        c->remove({"p3", "p60"});
    }
    auto c = Collection::open(d.path() / "c");
    EXPECT_EQ(c->stats().points, 78u);
    EXPECT_FALSE(c->get("p3", false));
    EXPECT_FALSE(c->get("p60", false));
    EXPECT_EQ(c->get("p70", false)->metadata["i"], 70);
    SearchRequest q;
    q.text = "word7";
    EXPECT_EQ(c->search(q).hits.at(0).id, "p7");
    EXPECT_GT(c->recovery().replayed_records, 0u);
}

TEST(Engine, ConcurrentWritesToSameIdAgree) {
    TempDir d;
    auto view = [](const Collection& c) {
        std::vector<std::string> out;
        for (int i = 0; i < 5; ++i) {
            auto p = c.get("shared-" + std::to_string(i), true);
            out.push_back(p ? p->metadata.dump() + "/" + std::to_string(p->vector[0]) : "-");
        }
        out.push_back(std::to_string(c.stats().points));
        return out;
    };
    std::vector<std::string> before;
    {
        auto c = Collection::create(d.path() / "c", cfg());
        std::vector<std::thread> ts;
        for (int t = 0; t < 4; ++t) {
            ts.emplace_back([&, t] {
                for (int i = 0; i < 50; ++i) {
                    PointInput p = point(static_cast<std::size_t>(t * 1000 + i), {{"t", t}});
                    p.id = "shared-" + std::to_string(i % 5);
                    c->upsert({p});
                    if (i % 7 == 0) c->remove({p.id});
                }
            });
        }
        for (auto& t : ts) t.join();
        before = view(*c);
    }
    // Replaying the WAL must reach exactly the state the live collection had.
    auto c = Collection::open(d.path() / "c");
    EXPECT_EQ(view(*c), before);
}

TEST(Engine, ManagerLifecycle) {
    TempDir d;
    {
        CollectionManager m(d.path());
        EXPECT_THROW(m.create(cfg("bad name!")), std::invalid_argument);
        m.create(cfg("a"));
        EXPECT_THROW(m.create(cfg("a")), Conflict);
        m.create(cfg("b"));
        m.get("a")->upsert({point(1)});
        EXPECT_EQ(m.list(), (std::vector<std::string>{"a", "b"}));
        m.drop("b");
        EXPECT_THROW(m.drop("b"), NotFound);
        EXPECT_EQ(m.get("b"), nullptr);
    }
    CollectionManager m(d.path());
    EXPECT_EQ(m.list(), std::vector<std::string>{"a"});
    EXPECT_TRUE(m.get("a")->get("p1", false));
}
