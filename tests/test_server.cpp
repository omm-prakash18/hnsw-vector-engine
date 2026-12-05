#include <gtest/gtest.h>

#include <httplib.h>

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "hve/engine/errors.hpp"
#include "hve/server/app.hpp"
#include "hve/server/http_server.hpp"
#include "hve/server/sha256.hpp"
#include "test_util.hpp"

using namespace hve;
using namespace hve::server;
using hve::test::TempDir;

namespace {

const std::string kAdminKey = "admin-key-0123456789";
const std::string kReadKey = "read-key-0123456789";

struct Fixture {
    TempDir dir;
    std::vector<std::string> logs;
    std::mutex log_mu;
    std::unique_ptr<App> app;

    explicit Fixture(ServerConfig cfg = with_keys()) {
        cfg.data_dir = dir.path().string();
        auto mgr = std::make_shared<CollectionManager>(dir.path());
        app = std::make_unique<App>(cfg, mgr, [this](const std::string& l) {
            std::lock_guard g(log_mu);
            logs.push_back(l);
        });
    }

    static ServerConfig with_keys() {
        ServerConfig c;
        c.api_keys = {{"admin", sha256_hex(kAdminKey), Role::Admin}, {"reader", sha256_hex(kReadKey), Role::Read}};
        return c;
    }

    HttpResponse call(const std::string& method, const std::string& path, const Json& body = Json(),
                      const std::string& key = kAdminKey, Headers extra = {}) {
        HttpRequest r;
        r.method = method;
        r.path = path;
        auto q = path.find('?');
        if (q != std::string::npos) {
            r.path = path.substr(0, q);
            const std::string qs = path.substr(q + 1);
            auto eq = qs.find('=');
            r.query[qs.substr(0, eq)] = qs.substr(eq + 1);
        }
        if (!body.is_null()) r.body = body.dump();
        if (!key.empty()) r.headers["Authorization"] = "Bearer " + key;
        for (auto& [k, v] : extra) r.headers[k] = v;
        return app->handle(std::move(r));
    }
};

Json body_of(const HttpResponse& r) { return Json::parse(r.body); }

Json make_collection(std::size_t dim = 3) {
    return Json{{"name", "docs"}, {"dim", dim}, {"metric", "l2"}, {"text_fields", {"title"}}};
}

}  // namespace

TEST(Sha256, KnownVectors) {
    EXPECT_EQ(sha256_hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(sha256_hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_EQ(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    EXPECT_EQ(sha256_hex(std::string(1000000, 'a')), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    EXPECT_TRUE(constant_time_equal("abc", "abc"));
    EXPECT_FALSE(constant_time_equal("abc", "abd"));
    EXPECT_FALSE(constant_time_equal("abc", "ab"));
}

TEST(Server, HealthIsPublicAndHasRequestId) {
    Fixture f;
    auto r = f.call("GET", "/health", Json(), "");
    EXPECT_EQ(r.status, 200);
    EXPECT_EQ(body_of(r)["status"], "ok");
    const std::string id = r.headers["X-Request-Id"];
    EXPECT_EQ(id.size(), 36u);
    EXPECT_EQ(id[14], '7');  // UUIDv7

    r = f.call("GET", "/health", Json(), "", {{"X-Request-Id", "my-trace.42"}});
    EXPECT_EQ(r.headers["X-Request-Id"], "my-trace.42");
    r = f.call("GET", "/health", Json(), "", {{"X-Request-Id", "bad id with spaces"}});
    EXPECT_NE(r.headers["X-Request-Id"], "bad id with spaces");
}

TEST(Server, AuthAndRoles) {
    Fixture f;
    auto r = f.call("GET", "/v1/collections", Json(), "");
    EXPECT_EQ(r.status, 401);
    EXPECT_EQ(body_of(r)["error"]["code"], "unauthorized");
    EXPECT_EQ(r.headers["WWW-Authenticate"], "Bearer");
    EXPECT_FALSE(body_of(r)["error"]["request_id"].get<std::string>().empty());

    EXPECT_EQ(f.call("GET", "/v1/collections", Json(), "wrong-key-xxxxxxxx").status, 401);
    EXPECT_EQ(f.call("GET", "/v1/collections", Json(), kReadKey).status, 200);
    r = f.call("POST", "/v1/collections", make_collection(), kReadKey);
    EXPECT_EQ(r.status, 403);
    EXPECT_EQ(body_of(r)["error"]["code"], "forbidden");
    EXPECT_EQ(f.call("POST", "/v1/collections", make_collection()).status, 201);

    // Keys never show up in logs.
    for (const auto& l : f.logs) {
        EXPECT_EQ(l.find(kAdminKey), std::string::npos);
        EXPECT_EQ(l.find(kReadKey), std::string::npos);
    }
}

TEST(Server, NoKeysMeansOpen) {
    Fixture f(ServerConfig{});
    EXPECT_EQ(f.call("POST", "/v1/collections", make_collection(), "").status, 201);
}

TEST(Server, FullApiFlow) {
    Fixture f;
    ASSERT_EQ(f.call("POST", "/v1/collections", make_collection()).status, 201);
    EXPECT_EQ(f.call("POST", "/v1/collections", make_collection()).status, 409);

    Json pts = Json::array();
    for (int i = 0; i < 20; ++i) {
        pts.push_back({{"id", "d" + std::to_string(i)},
                       {"vector", {i * 1.0, 0.0, 1.0}},
                       {"text", {{"title", i == 5 ? "apple pie recipe" : "graph number " + std::to_string(i)}}},
                       {"metadata", {{"i", i}, {"even", i % 2 == 0}}}});
    }
    auto r = f.call("POST", "/v1/collections/docs/points", {{"points", pts}});
    ASSERT_EQ(r.status, 200) << r.body;
    EXPECT_EQ(body_of(r)["upserted"], 20);

    r = f.call("GET", "/v1/collections/docs/points/d3?with_vector=true");
    ASSERT_EQ(r.status, 200);
    EXPECT_EQ(body_of(r)["metadata"]["i"], 3);
    EXPECT_EQ(body_of(r)["vector"].size(), 3u);
    EXPECT_EQ(f.call("GET", "/v1/collections/docs/points/zzz").status, 404);

    r = f.call("POST", "/v1/collections/docs/search",
               {{"vector", {4.1, 0.0, 1.0}}, {"k", 3}, {"filter", {{"even", true}}}});
    ASSERT_EQ(r.status, 200) << r.body;
    auto j = body_of(r);
    EXPECT_EQ(j["hits"][0]["id"], "d4");
    EXPECT_TRUE(j.contains("plan"));
    EXPECT_TRUE(j.contains("took_ms"));
    for (const auto& h : j["hits"]) EXPECT_TRUE(h["metadata"]["even"].get<bool>());

    r = f.call("POST", "/v1/collections/docs/search", {{"text", "apple"}, {"k", 1}});
    EXPECT_EQ(body_of(r)["hits"][0]["id"], "d5");

    r = f.call("POST", "/v1/collections/docs/search",
               {{"vector", {5.0, 0.0, 1.0}}, {"text", "apple"}, {"fusion", {{"type", "weighted"}, {"alpha", 0.5}}}});
    EXPECT_EQ(body_of(r)["hits"][0]["id"], "d5");

    r = f.call("POST", "/v1/collections/docs/points/delete", {{"ids", {"d4", "nope"}}});
    EXPECT_EQ(body_of(r)["deleted"], 1);

    r = f.call("GET", "/v1/collections/docs");
    EXPECT_EQ(body_of(r)["stats"]["count"], 19);
    EXPECT_EQ(body_of(f.call("GET", "/v1/collections"))["collections"][0]["count"], 19);
    EXPECT_GT(body_of(f.call("POST", "/v1/collections/docs/snapshot"))["lsn"].get<long long>(), 0);
    EXPECT_EQ(f.call("POST", "/v1/collections/docs/snapshot", Json::object(), kReadKey).status, 403);

    EXPECT_EQ(f.call("DELETE", "/v1/collections/docs").status, 204);
    EXPECT_EQ(f.call("GET", "/v1/collections/docs").status, 404);
}

TEST(Server, BadRequestsAreJsonErrors) {
    Fixture f;
    f.call("POST", "/v1/collections", make_collection());
    auto r = f.call("POST", "/v1/collections/docs/points", {{"points", {{{"id", "x"}, {"vector", {1, 2}}}}}});
    EXPECT_EQ(r.status, 400);
    EXPECT_EQ(body_of(r)["error"]["code"], "bad_request");

    HttpRequest raw;
    raw.method = "POST";
    raw.path = "/v1/collections/docs/search";
    raw.body = "{not json";
    raw.headers["Authorization"] = "Bearer " + kAdminKey;
    EXPECT_EQ(f.app->handle(raw).status, 400);

    EXPECT_EQ(f.call("POST", "/v1/collections/docs/search", {{"k", 3}}).status, 400);  // no vector or text
    EXPECT_EQ(f.call("POST", "/v1/collections/docs/search", {{"vector", {1, 2, 3}}, {"k", 0}}).status, 400);
    EXPECT_EQ(f.call("POST", "/v1/collections/docs/search", {{"vector", {1, 2, 3}}, {"filter", {{"a", {{"$nope", 1}}}}}}).status,
              400);
    EXPECT_EQ(f.call("POST", "/v1/collections/missing/search", {{"vector", {1, 2, 3}}}).status, 404);
    EXPECT_EQ(f.call("GET", "/no/such/route").status, 404);
    r = f.call("PUT", "/v1/collections");
    EXPECT_EQ(r.status, 405);
    EXPECT_NE(r.headers["Allow"].find("POST"), std::string::npos);
}

TEST(Server, BodyLimit) {
    ServerConfig c = Fixture::with_keys();
    c.max_body_bytes = 1024;
    Fixture f(c);
    Json big{{"name", std::string(2000, 'x')}};
    auto r = f.call("POST", "/v1/collections", big);
    EXPECT_EQ(r.status, 413);
    EXPECT_EQ(body_of(r)["error"]["code"], "payload_too_large");
}

TEST(Server, RateLimit) {
    ServerConfig c = Fixture::with_keys();
    c.read_rps = 2;
    Fixture f(c);
    EXPECT_EQ(f.call("GET", "/v1/collections").status, 200);
    EXPECT_EQ(f.call("GET", "/v1/collections").status, 200);
    auto r = f.call("GET", "/v1/collections");
    EXPECT_EQ(r.status, 429);
    EXPECT_FALSE(r.headers["Retry-After"].empty());
    EXPECT_EQ(f.call("GET", "/health", Json(), "").status, 200);  // public routes are not limited
}

TEST(Server, RateLimitRefills) {
    auto now = std::make_shared<Clock::time_point>(Clock::now());
    auto limit = mw::rate_limit(1, 1, [now] { return *now; });
    HttpRequest req;
    HttpResponse res;
    Context ctx{req, res};
    int ran = 0;
    limit(ctx, [&] { ++ran; });
    EXPECT_THROW(limit(ctx, [&] { ++ran; }), HttpError);
    *now += std::chrono::milliseconds(1100);
    limit(ctx, [&] { ++ran; });
    EXPECT_EQ(ran, 2);
}

TEST(Server, ConcurrencyLimit) {
    auto limit = mw::concurrency_limit(1);
    HttpRequest req;
    HttpResponse res;
    Context ctx{req, res};
    ctx.heavy = true;
    bool inner_rejected = false;
    limit(ctx, [&] {
        try {
            limit(ctx, [] {});
        } catch (const HttpError& e) {
            inner_rejected = e.status == 503;
        }
    });
    EXPECT_TRUE(inner_rejected);
    bool ran = false;
    limit(ctx, [&] { ran = true; });  // slot released
    EXPECT_TRUE(ran);
}

TEST(Server, Cors) {
    ServerConfig c = Fixture::with_keys();
    c.cors_origins = {"https://app.example"};
    Fixture f(c);
    auto r = f.call("OPTIONS", "/v1/collections", Json(), "",
                    {{"Origin", "https://app.example"}, {"Access-Control-Request-Method", "POST"}});
    EXPECT_EQ(r.status, 204);
    EXPECT_EQ(r.headers["Access-Control-Allow-Origin"], "https://app.example");
    r = f.call("GET", "/v1/collections", Json(), kAdminKey, {{"Origin", "https://app.example"}});
    EXPECT_EQ(r.headers["Access-Control-Allow-Origin"], "https://app.example");
    r = f.call("GET", "/v1/collections", Json(), kAdminKey, {{"Origin", "https://evil.example"}});
    EXPECT_EQ(r.headers.count("Access-Control-Allow-Origin"), 0u);
}

TEST(Server, TimeoutReturns408) {
    Fixture f;
    f.call("POST", "/v1/collections", make_collection());
    f.call("POST", "/v1/collections/docs/points", {{"points", {{{"id", "a"}, {"vector", {1, 2, 3}}}}}});
    // The engine gives up once the deadline has passed...
    SearchRequest s;
    s.vector = std::vector<float>{1, 2, 3};
    s.deadline = Clock::now() - std::chrono::milliseconds(1);
    EXPECT_THROW(f.app->collections().get("docs")->search(s), Timeout);
    // ...and Recover turns that into a 408 with the "timeout" code.
    Pipeline p;
    p.add(mw::recover({}));
    HttpRequest req;
    HttpResponse res;
    Context ctx{req, res};
    p.run(ctx, [&](Context&) { f.app->collections().get("docs")->search(s); });
    EXPECT_EQ(res.status, 408);
    EXPECT_EQ(Json::parse(res.body)["error"]["code"], "timeout");
}

TEST(Server, MetricsAndAccessLog) {
    Fixture f;
    f.call("GET", "/health", Json(), "");
    f.call("GET", "/v1/collections");
    EXPECT_EQ(f.app->metrics().count("GET", "/health", 200), 1u);
    EXPECT_EQ(f.app->metrics().count("GET", "/v1/collections", 200), 1u);
    f.call("POST", "/v1/collections", make_collection());
    auto r = f.call("GET", "/metrics");
    EXPECT_EQ(r.status, 200);
    EXPECT_NE(r.body.find("hve_http_requests_total{method=\"GET\",route=\"/health\",status=\"200\"} 1"), std::string::npos);
    EXPECT_NE(r.body.find("hve_collection_points{collection=\"docs\"} 0"), std::string::npos);
    EXPECT_NE(r.body.find("hve_http_request_duration_seconds_bucket"), std::string::npos);

    ASSERT_FALSE(f.logs.empty());
    const Json line = Json::parse(f.logs.front());
    EXPECT_EQ(line["route"], "/health");
    EXPECT_EQ(line["status"], 200);
    EXPECT_FALSE(line["request_id"].get<std::string>().empty());
}

TEST(Server, InternalErrorsHideDetails) {
    Pipeline p;
    std::vector<std::string> logs;
    p.add(mw::recover([&](const std::string& l) { logs.push_back(l); }));
    HttpRequest req;
    HttpResponse res;
    Context ctx{req, res};
    p.run(ctx, [](Context&) { throw std::runtime_error("secret detail"); });
    EXPECT_EQ(res.status, 500);
    EXPECT_EQ(res.body.find("secret"), std::string::npos);
    ASSERT_EQ(logs.size(), 1u);
    EXPECT_NE(logs[0].find("secret detail"), std::string::npos);
}

TEST(Server, ConfigFromJsonAndEnv) {
    Json j{{"bind", "127.0.0.1:9000"},
           {"threads", 4},
           {"wal_sync", "always"},
           {"api_keys", {{{"name", "ci"}, {"sha256", sha256_hex(kReadKey)}, {"role", "read"}}}}};
    auto c = server_config_from_json(j);
    EXPECT_EQ(c.host, "127.0.0.1");
    EXPECT_EQ(c.port, 9000);
    EXPECT_EQ(c.threads, 4u);
    EXPECT_EQ(c.wal_sync, SyncPolicy::Always);
    ASSERT_EQ(c.api_keys.size(), 1u);
    EXPECT_EQ(c.api_keys[0].role, Role::Read);
    EXPECT_THROW(server_config_from_json(Json{{"threads", 0}}), std::invalid_argument);
    EXPECT_THROW(server_config_from_json(Json{{"wal_sync", "sometimes"}}), std::invalid_argument);

    std::map<std::string, std::string> env{{"HVE_BIND", "0.0.0.0:7000"}, {"HVE_API_KEY", kAdminKey}, {"HVE_READ_RPS", "5"}};
    auto lookup = [&](const std::string& k) -> std::optional<std::string> {
        auto it = env.find(k);
        return it == env.end() ? std::nullopt : std::optional<std::string>(it->second);
    };
    auto e = load_config(std::nullopt, lookup);
    EXPECT_EQ(e.port, 7000);
    EXPECT_EQ(e.read_rps, 5);
    ASSERT_EQ(e.api_keys.size(), 1u);
    EXPECT_EQ(e.api_keys[0].role, Role::Admin);
    EXPECT_EQ(e.api_keys[0].sha256_hex, sha256_hex(kAdminKey));
    env["HVE_THREADS"] = "lots";
    EXPECT_THROW(load_config(std::nullopt, lookup), std::invalid_argument);
}

TEST(Server, RealSocket) {
    Fixture f;
    HttpServer server(*f.app, 2);
    const int port = server.bind("127.0.0.1", 0);
    ASSERT_GT(port, 0);
    std::thread t([&] { server.run(); });
    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(5, 0);
    httplib::Result r;
    for (int i = 0; i < 50 && !r; ++i) {
        r = cli.Get("/health");
        if (!r) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 200);
    EXPECT_EQ(Json::parse(r->body)["status"], "ok");
    EXPECT_TRUE(r->has_header("X-Request-Id"));
    auto u = cli.Get("/v1/collections");
    ASSERT_TRUE(u);
    EXPECT_EQ(u->status, 401);
    server.stop();
    t.join();
}
