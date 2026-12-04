#include <gtest/gtest.h>

#include <map>
#include <random>
#include <set>
#include <sstream>

#include "hve/filter/metadata_store.hpp"
#include "hve/hnsw/hnsw.hpp"

using namespace hve;

namespace {

std::set<Id> ids_of(const Bitmap& b) {
    std::set<Id> s;
    for (std::uint32_t v : b) s.insert(v);
    return s;
}

std::set<Id> run(const MetadataStore& m, const char* filter) {
    return ids_of(m.evaluate(parse_filter(Json::parse(filter))));
}

// 0: en 2019 [rust, db]    draft
// 1: en 2021 [go]
// 2: de 2023 [rust]        score 4.5
// 3: fr 2024 []            score 9
// 4: (no fields)
MetadataStore sample() {
    MetadataStore m;
    m.set(0, Json::parse(R"({"lang":"en","year":2019,"tags":["rust","db"],"draft":true})"));
    m.set(1, Json::parse(R"({"lang":"en","year":2021,"tags":["go"]})"));
    m.set(2, Json::parse(R"({"lang":"de","year":2023,"tags":["rust"],"score":4.5})"));
    m.set(3, Json::parse(R"({"lang":"fr","year":2024,"tags":[],"score":9})"));
    m.set(4, Json());
    return m;
}

void expect_filter_error(const char* filter, const char* message_part) {
    try {
        parse_filter(Json::parse(filter));
        ADD_FAILURE() << "no error for " << filter;
    } catch (const FilterError& e) {
        EXPECT_NE(std::string(e.what()).find(message_part), std::string::npos) << e.what();
    }
}

}  // namespace

using S = std::set<Id>;

TEST(Filter, EqualityOnStringsNumbersBoolsAndArrays) {
    auto m = sample();
    EXPECT_EQ(run(m, R"({"lang":"en"})"), (S{0, 1}));
    EXPECT_EQ(run(m, R"({"lang":{"$eq":"de"}})"), (S{2}));
    EXPECT_EQ(run(m, R"({"year":2021})"), (S{1}));
    EXPECT_EQ(run(m, R"({"year":2021.0})"), (S{1}));  // numbers compare as numbers
    EXPECT_EQ(run(m, R"({"draft":true})"), (S{0}));
    EXPECT_EQ(run(m, R"({"draft":"true"})"), S{});    // string is not bool
    EXPECT_EQ(run(m, R"({"tags":"rust"})"), (S{0, 2}));  // array field: contains
    EXPECT_EQ(run(m, R"({"lang":"xx"})"), S{});
    EXPECT_EQ(run(m, R"({"nofield":1})"), S{});
}

TEST(Filter, NotEqualIncludesDocsWithoutTheField) {
    auto m = sample();
    EXPECT_EQ(run(m, R"({"lang":{"$ne":"en"}})"), (S{2, 3, 4}));
    EXPECT_EQ(run(m, R"({"tags":{"$ne":"rust"}})"), (S{1, 3, 4}));
}

TEST(Filter, RangesIncludeOrExcludeTheBoundary) {
    auto m = sample();
    EXPECT_EQ(run(m, R"({"year":{"$gt":2021}})"), (S{2, 3}));
    EXPECT_EQ(run(m, R"({"year":{"$gte":2021}})"), (S{1, 2, 3}));
    EXPECT_EQ(run(m, R"({"year":{"$lt":2021}})"), (S{0}));
    EXPECT_EQ(run(m, R"({"year":{"$lte":2021}})"), (S{0, 1}));
    EXPECT_EQ(run(m, R"({"year":{"$gte":2020,"$lt":2024}})"), (S{1, 2}));  // two ops = AND
    EXPECT_EQ(run(m, R"({"score":{"$gt":4.4}})"), (S{2, 3}));
    EXPECT_EQ(run(m, R"({"lang":{"$gt":0}})"), S{});  // strings are never in a numeric range
}

TEST(Filter, InNinExists) {
    auto m = sample();
    EXPECT_EQ(run(m, R"({"lang":{"$in":["de","fr"]}})"), (S{2, 3}));
    EXPECT_EQ(run(m, R"({"tags":{"$in":["go","db"]}})"), (S{0, 1}));
    EXPECT_EQ(run(m, R"({"year":{"$in":[2019,2024]}})"), (S{0, 3}));
    EXPECT_EQ(run(m, R"({"lang":{"$in":[]}})"), S{});
    EXPECT_EQ(run(m, R"({"lang":{"$nin":["en"]}})"), (S{2, 3, 4}));
    EXPECT_EQ(run(m, R"({"score":{"$exists":true}})"), (S{2, 3}));
    EXPECT_EQ(run(m, R"({"score":{"$exists":false}})"), (S{0, 1, 4}));
    EXPECT_EQ(run(m, R"({"tags":{"$exists":true}})"), (S{0, 1, 2, 3}));  // empty array still exists
}

TEST(Filter, AndOrNotAndNesting) {
    auto m = sample();
    EXPECT_EQ(run(m, R"({})"), (S{0, 1, 2, 3, 4}));
    EXPECT_EQ(run(m, R"({"lang":"en","year":{"$gt":2020}})"), (S{1}));  // implicit AND
    EXPECT_EQ(run(m, R"({"$and":[{"tags":"rust"},{"lang":"de"}]})"), (S{2}));
    EXPECT_EQ(run(m, R"({"$or":[{"lang":"fr"},{"draft":true}]})"), (S{0, 3}));
    EXPECT_EQ(run(m, R"({"$not":{"lang":"en"}})"), (S{2, 3, 4}));
    EXPECT_EQ(run(m, R"({"$or":[{"$and":[{"lang":"en"},{"$not":{"draft":true}}]},{"score":{"$gte":9}}]})"), (S{1, 3}));
    EXPECT_EQ(run(m, R"({"$not":{}})"), S{});
}

TEST(Filter, BadFiltersGiveClearErrors) {
    expect_filter_error(R"([1,2])", "must be a JSON object");
    expect_filter_error(R"({"year":{"$between":[1,2]}})", "unknown operator \"$between\"");
    expect_filter_error(R"({"$xor":[]})", "unknown operator");
    expect_filter_error(R"({"year":{"$gt":"2020"}})", "$gt needs a number");
    expect_filter_error(R"({"tag":{"$in":"rust"}})", "$in needs an array");
    expect_filter_error(R"({"tag":{"$in":[{"a":1}]}})", "$in values");
    expect_filter_error(R"({"tag":{"$exists":1}})", "$exists needs true or false");
    expect_filter_error(R"({"tag":null})", "null");
    expect_filter_error(R"({"tag":["a","b"]})", "use {\"$in\"");
    expect_filter_error(R"({"tag":{}})", "empty operator object");
    expect_filter_error(R"({"$and":{}})", "$and needs an array");
    expect_filter_error(R"({"$or":[]})", "at least one");
    expect_filter_error(R"({"lang":{"$eq":["x"]}})", "$eq needs");
    // Error names the field.
    expect_filter_error(R"({"year":{"$lt":"x"}})", "field \"year\"");

    std::string deep = "{}";
    for (int i = 0; i < 40; ++i) deep = R"({"$not":)" + deep + "}";
    expect_filter_error(deep.c_str(), "nested too deeply");
}

TEST(Filter, BadMetadataIsRejectedWithoutChangingTheStore) {
    MetadataStore m;
    m.set(1, Json::parse(R"({"a":1})"));
    EXPECT_THROW(m.set(1, Json::parse(R"({"nested":{"x":1}})")), FilterError);
    EXPECT_THROW(m.set(1, Json::parse(R"({"arr":[[1]]})")), FilterError);
    EXPECT_THROW(m.set(1, Json::parse(R"([1,2])")), FilterError);
    EXPECT_THROW(m.set(1, Json::parse(R"({"$bad":1})")), FilterError);
    EXPECT_EQ(run(m, R"({"a":1})"), (S{1}));  // old value still there
}

TEST(Filter, SetReplacesAndRemoveForgets) {
    auto m = sample();
    m.set(0, Json::parse(R"({"lang":"de"})"));
    EXPECT_EQ(run(m, R"({"lang":"en"})"), (S{1}));
    EXPECT_EQ(run(m, R"({"lang":"de"})"), (S{0, 2}));
    EXPECT_EQ(run(m, R"({"tags":"rust"})"), (S{2}));
    EXPECT_EQ(run(m, R"({"draft":{"$exists":true}})"), S{});
    EXPECT_TRUE(m.remove(2));
    EXPECT_FALSE(m.remove(2));
    EXPECT_EQ(run(m, R"({"lang":"de"})"), (S{0}));
    EXPECT_EQ(run(m, R"({"lang":{"$ne":"de"}})"), (S{1, 3, 4}));  // removed id not in "all"
    EXPECT_EQ(m.size(), 4u);
    EXPECT_EQ(m.get(2), nullptr);
    ASSERT_NE(m.get(0), nullptr);
    EXPECT_EQ((*m.get(0))["lang"], "de");
}

TEST(Filter, Selectivity) {
    auto m = sample();
    EXPECT_DOUBLE_EQ(m.selectivity(parse_filter(Json::parse(R"({"lang":"en"})"))), 0.4);
    EXPECT_DOUBLE_EQ(m.selectivity(parse_filter(Json::object())), 1.0);
    EXPECT_DOUBLE_EQ(MetadataStore().selectivity(parse_filter(Json::object())), 1.0);
}

// The indexed evaluation must agree with checking every document one by one.
TEST(Filter, IndexAgreesWithDirectEvaluationOnRandomData) {
    std::mt19937 rng(5);
    const std::vector<std::string> langs = {"en", "de", "fr", "es"};
    const std::vector<std::string> tags = {"a", "b", "c", "d", "e"};
    MetadataStore m;
    std::map<Id, Json> docs;
    for (Id id = 0; id < 2000; ++id) {
        Json d = Json::object();
        if (rng() % 10) d["lang"] = langs[rng() % langs.size()];
        if (rng() % 4) d["year"] = 2000 + static_cast<int>(rng() % 25);
        if (rng() % 3) d["score"] = static_cast<double>(rng() % 1000) / 10.0;
        if (rng() % 2) d["flag"] = (rng() % 2) == 0;
        Json t = Json::array();
        for (const auto& tag : tags) {
            if (rng() % 3 == 0) t.push_back(tag);
        }
        if (rng() % 5) d["tags"] = t;
        m.set(id, d);
        docs[id] = d;
    }
    // Remove some and change some, so the index has had to update.
    for (Id id = 0; id < 2000; id += 17) {
        m.remove(id);
        docs.erase(id);
    }
    for (Id id = 5; id < 2000; id += 23) {
        if (!docs.count(id)) continue;
        Json d = {{"lang", "en"}, {"year", 2010}};
        m.set(id, d);
        docs[id] = d;
    }

    const std::vector<const char*> filters = {
        R"({"lang":"en"})",
        R"({"year":{"$gte":2010,"$lt":2015}})",
        R"({"score":{"$gt":50}})",
        R"({"tags":"c"})",
        R"({"tags":{"$in":["a","e"]},"flag":true})",
        R"({"$or":[{"lang":{"$nin":["en","de"]}},{"year":{"$lte":2003}}]})",
        R"({"$not":{"tags":{"$exists":true}}})",
        R"({"lang":{"$ne":"fr"},"$and":[{"score":{"$exists":true}},{"$not":{"score":{"$gte":90}}}]})",
        R"({"flag":false,"$or":[{"tags":"b"},{"tags":"d"}],"year":{"$in":[2001,2002,2003,2020]}})",
    };
    for (const char* text : filters) {
        const auto f = parse_filter(Json::parse(text));
        S want;
        for (const auto& [id, d] : docs) {
            if (matches(d, f)) want.insert(id);
        }
        EXPECT_EQ(ids_of(m.evaluate(f)), want) << text;
    }
}

TEST(Filter, DrivesHnswSearch) {
    const std::size_t dim = 8;
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> u(-1, 1);
    Hnsw index(dim, Metric::L2);
    MetadataStore meta;
    for (Id id = 0; id < 3000; ++id) {
        std::vector<float> v(dim);
        for (auto& x : v) x = u(rng);
        index.insert(v);
        meta.set(id, Json{{"bucket", static_cast<int>(id % 10)}});
    }
    const auto f = parse_filter(Json::parse(R"({"bucket":{"$in":[3,7]}})"));
    const auto cb = meta.as_filter(f);
    std::size_t found = 0, total = 0;
    for (int q = 0; q < 50; ++q) {
        std::vector<float> query(dim);
        for (auto& x : query) x = u(rng);
        const auto got = index.search(query, 10, 64, &cb);
        const auto truth = index.brute_force(query, 10, &cb);
        ASSERT_EQ(got.size(), 10u);
        std::set<Id> t;
        for (const auto& h : truth) t.insert(h.id);
        for (const auto& h : got) {
            EXPECT_TRUE(h.id % 10 == 3 || h.id % 10 == 7);
            found += t.count(h.id);
        }
        total += truth.size();
    }
    EXPECT_GE(double(found) / double(total), 0.95);
}

TEST(Filter, SaveLoadRoundTrip) {
    auto a = sample();
    std::stringstream buf;
    a.save(buf);
    auto b = MetadataStore::load(buf);
    EXPECT_EQ(b->size(), a.size());
    for (const char* f : {R"({"lang":"en"})", R"({"tags":"rust"})", R"({"year":{"$gte":2021}})", R"({"score":{"$exists":false}})"}) {
        EXPECT_EQ(run(*b, f), run(a, f)) << f;
    }
    std::stringstream junk("garbage!");
    EXPECT_THROW(MetadataStore::load(junk), std::runtime_error);
}
