#include "hve/server/app.hpp"

#include <cmath>
#include <sstream>

#include "hve/engine/errors.hpp"

namespace hve::server {

namespace {

std::vector<std::string> split_path(const std::string& path) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : path) {
        if (c == '/') {
            if (!cur.empty()) out.push_back(std::move(cur));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(std::move(cur));
    return out;
}

Json parse_body(const Context& ctx) {
    if (ctx.req.body.empty()) throw BadRequest("request body must be a JSON object");
    Json j = Json::parse(ctx.req.body, nullptr, false);
    if (j.is_discarded()) throw BadRequest("request body is not valid JSON");
    if (!j.is_object()) throw BadRequest("request body must be a JSON object");
    return j;
}

bool query_flag(const Context& ctx, const std::string& name, bool def) {
    auto it = ctx.req.query.find(name);
    if (it == ctx.req.query.end()) return def;
    if (it->second == "true" || it->second == "1") return true;
    if (it->second == "false" || it->second == "0") return false;
    throw BadRequest("query parameter " + name + " must be true or false");
}

std::vector<float> parse_vector(const Json& v, const std::string& where) {
    if (!v.is_array()) throw BadRequest(where + " must be an array of numbers");
    std::vector<float> out;
    out.reserve(v.size());
    for (const auto& x : v) {
        if (!x.is_number()) throw BadRequest(where + " must be an array of numbers");
        out.push_back(x.get<float>());
    }
    return out;
}

std::size_t uint_field(const Json& j, const char* key, std::size_t def, std::size_t lo, std::size_t hi) {
    if (!j.contains(key) || j[key].is_null()) return def;
    if (!j[key].is_number_integer() || j[key].get<long long>() < static_cast<long long>(lo) ||
        j[key].get<long long>() > static_cast<long long>(hi)) {
        throw BadRequest(std::string("\"") + key + "\" must be a whole number between " + std::to_string(lo) + " and " +
                         std::to_string(hi));
    }
    return j[key].get<std::size_t>();
}

bool bool_field(const Json& j, const char* key, bool def) {
    if (!j.contains(key)) return def;
    if (!j[key].is_boolean()) throw BadRequest(std::string("\"") + key + "\" must be true or false");
    return j[key].get<bool>();
}

std::vector<PointInput> parse_points(const Json& body) {
    if (!body.contains("points") || !body["points"].is_array()) throw BadRequest("\"points\" must be an array");
    std::vector<PointInput> pts;
    pts.reserve(body["points"].size());
    std::size_t i = 0;
    for (const auto& p : body["points"]) {
        const std::string where = "points[" + std::to_string(i++) + "]";
        if (!p.is_object()) throw BadRequest(where + " must be an object");
        PointInput in;
        if (!p.contains("id") || !p["id"].is_string()) throw BadRequest(where + ".id must be a string");
        in.id = p["id"].get<std::string>();
        if (!p.contains("vector")) throw BadRequest(where + ".vector is required");
        in.vector = parse_vector(p["vector"], where + ".vector");
        in.text = p.value("text", Json());
        in.metadata = p.value("metadata", Json());
        pts.push_back(std::move(in));
    }
    return pts;
}

SearchRequest parse_search(const Json& b, const Context& ctx) {
    SearchRequest r;
    if (b.contains("vector") && !b["vector"].is_null()) r.vector = parse_vector(b["vector"], "vector");
    if (b.contains("text") && !b["text"].is_null()) {
        if (!b["text"].is_string()) throw BadRequest("\"text\" must be a string");
        r.text = b["text"].get<std::string>();
    }
    if (!r.vector && !r.text) throw BadRequest("give \"vector\", \"text\" or both");
    r.k = uint_field(b, "k", 10, 1, 10000);
    r.ef = uint_field(b, "ef", 0, 0, 100000);
    r.filter = b.value("filter", Json());
    r.with_metadata = bool_field(b, "with_metadata", true);
    r.with_vector = bool_field(b, "with_vector", false);
    if (b.contains("fusion") && !b["fusion"].is_null()) {
        const Json& f = b["fusion"];
        if (!f.is_object()) throw BadRequest("\"fusion\" must be an object");
        const std::string type = f.value("type", "rrf");
        if (type == "rrf") {
            r.fusion.type = FusionType::Rrf;
            if (f.contains("k")) {
                if (!f["k"].is_number() || f["k"].get<double>() <= 0) throw BadRequest("fusion.k must be a number > 0");
                r.fusion.rrf_k = f["k"].get<double>();
            }
        } else if (type == "weighted") {
            r.fusion.type = FusionType::Weighted;
            if (f.contains("alpha")) {
                if (!f["alpha"].is_number() || f["alpha"].get<double>() < 0 || f["alpha"].get<double>() > 1) {
                    throw BadRequest("fusion.alpha must be between 0 and 1");
                }
                r.fusion.alpha = f["alpha"].get<double>();
            }
        } else {
            throw BadRequest("fusion.type must be rrf or weighted");
        }
    }
    r.deadline = ctx.deadline;
    if (b.contains("timeout_ms")) {
        const auto ms = uint_field(b, "timeout_ms", 0, 1, 3600000);
        const auto d = ctx.start + std::chrono::milliseconds(ms);
        if (!r.deadline || d < *r.deadline) r.deadline = d;
    }
    return r;
}

Json stats_json(const CollectionStats& s) {
    return Json{{"count", s.points},          {"deleted", s.deleted},     {"graph_nodes", s.graph_nodes},
                {"text_docs", s.text_docs},   {"memory_bytes", s.memory_bytes}, {"last_lsn", s.last_lsn},
                {"last_snapshot_lsn", s.last_snapshot_lsn}};
}

}  // namespace

void Router::add(std::string method, std::string pattern, Role role, bool heavy, bool write, Handler h) {
    Route r{std::move(method), pattern, role, heavy, write, std::move(h), split_path(pattern)};
    routes_.push_back(std::move(r));
}

Router::Match Router::match(const std::string& method, const std::string& path,
                            std::map<std::string, std::string>& params) const {
    Match m;
    const auto parts = split_path(path);
    for (const auto& r : routes_) {
        if (r.parts.size() != parts.size()) continue;
        std::map<std::string, std::string> p;
        bool ok = true;
        for (std::size_t i = 0; i < parts.size() && ok; ++i) {
            const auto& want = r.parts[i];
            if (want.size() > 2 && want.front() == '{' && want.back() == '}') {
                p[want.substr(1, want.size() - 2)] = parts[i];
            } else {
                ok = want == parts[i];
            }
        }
        if (!ok) continue;
        if (r.method == method) {
            m.route = &r;
            params = std::move(p);
            return m;
        }
        m.allowed.push_back(r.method);
    }
    return m;
}

App::App(ServerConfig cfg, std::shared_ptr<CollectionManager> mgr, LogSink log)
    : cfg_(std::move(cfg)), mgr_(std::move(mgr)), log_(std::move(log)) {
    pipeline_.add(mw::request_id());
    if (cfg_.log_requests) pipeline_.add(mw::access_log(log_));
    pipeline_.add(mw::metrics(metrics_));
    if (!cfg_.cors_origins.empty()) pipeline_.add(mw::cors(cfg_.cors_origins));
    pipeline_.add(mw::recover(log_));
    pipeline_.add(mw::body_limit(cfg_.max_body_bytes));
    pipeline_.add(mw::auth(cfg_.api_keys));
    pipeline_.add(mw::rate_limit(cfg_.read_rps, cfg_.write_rps));
    pipeline_.add(mw::timeout(std::chrono::milliseconds(cfg_.request_timeout_ms)));
    pipeline_.add(mw::concurrency_limit(cfg_.max_inflight_heavy));

    std::weak_ptr<CollectionManager> weak = mgr_;
    metrics_.set_collector([weak] {
        auto m = weak.lock();
        if (!m) return std::string();
        std::ostringstream o;
        o << "# HELP hve_collection_points Live points per collection.\n# TYPE hve_collection_points gauge\n";
        std::ostringstream lsn;
        lsn << "# HELP hve_collection_last_lsn Last WAL sequence number.\n# TYPE hve_collection_last_lsn gauge\n";
        for (const auto& name : m->list()) {
            auto c = m->get(name);
            if (!c) continue;
            const auto s = c->stats();
            o << "hve_collection_points{collection=\"" << name << "\"} " << s.points << "\n";
            lsn << "hve_collection_last_lsn{collection=\"" << name << "\"} " << s.last_lsn << "\n";
        }
        return o.str() + lsn.str();
    });
    routes();
}

std::shared_ptr<Collection> App::collection(const Context& ctx) const {
    const std::string& name = ctx.params.at("name");
    auto c = mgr_->get(name);
    if (!c) throw NotFound("collection '" + name + "' not found");
    return c;
}

void App::routes() {
    const bool heavy = true, light = false, write = true, read = false;

    router_.add("GET", "/health", Role::None, light, read, [](Context& c) { c.res.json(200, {{"status", "ok"}}); });
    router_.add("GET", "/metrics", Role::Read, light, read, [this](Context& c) {
        c.res.text(200, metrics_.render(), "text/plain; version=0.0.4");
    });

    router_.add("POST", "/v1/collections", Role::Write, light, write, [this](Context& c) {
        const CollectionConfig cfg = config_from_json(parse_body(c));
        auto col = mgr_->create(cfg);
        c.res.json(201, config_to_json(col->config()));
    });
    router_.add("GET", "/v1/collections", Role::Read, light, read, [this](Context& c) {
        Json arr = Json::array();
        for (const auto& name : mgr_->list()) {
            if (auto col = mgr_->get(name)) arr.push_back({{"name", name}, {"count", col->stats().points}});
        }
        c.res.json(200, {{"collections", arr}});
    });
    router_.add("GET", "/v1/collections/{name}", Role::Read, light, read, [this](Context& c) {
        auto col = collection(c);
        Json j = config_to_json(col->config());
        j["stats"] = stats_json(col->stats());
        c.res.json(200, j);
    });
    router_.add("DELETE", "/v1/collections/{name}", Role::Admin, light, write, [this](Context& c) {
        mgr_->drop(c.params.at("name"));
        c.res.status = 204;
        c.res.body.clear();
    });

    router_.add("POST", "/v1/collections/{name}/points", Role::Write, heavy, write, [this](Context& c) {
        auto col = collection(c);
        const auto r = col->upsert(parse_points(parse_body(c)));
        c.res.json(200, {{"upserted", r.upserted}, {"lsn", r.lsn}});
    });
    router_.add("GET", "/v1/collections/{name}/points/{id}", Role::Read, light, read, [this](Context& c) {
        auto col = collection(c);
        const bool with_vector = query_flag(c, "with_vector", false);
        auto p = col->get(c.params.at("id"), with_vector);
        if (!p) throw NotFound("point '" + c.params.at("id") + "' not found");
        Json j{{"id", p->id}, {"metadata", p->metadata}};
        if (with_vector) j["vector"] = p->vector;
        c.res.json(200, j);
    });
    router_.add("POST", "/v1/collections/{name}/points/delete", Role::Write, light, write, [this](Context& c) {
        auto col = collection(c);
        const Json b = parse_body(c);
        if (!b.contains("ids") || !b["ids"].is_array()) throw BadRequest("\"ids\" must be an array of strings");
        std::vector<std::string> ids;
        for (const auto& id : b["ids"]) {
            if (!id.is_string()) throw BadRequest("\"ids\" must be an array of strings");
            ids.push_back(id.get<std::string>());
        }
        c.res.json(200, {{"deleted", col->remove(ids)}});
    });

    router_.add("POST", "/v1/collections/{name}/search", Role::Read, heavy, read, [this](Context& c) {
        auto col = collection(c);
        const SearchRequest req = parse_search(parse_body(c), c);
        const auto t0 = Clock::now();
        const SearchResult res = col->search(req);
        const double took = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        Json hits = Json::array();
        for (const auto& h : res.hits) {
            Json hj{{"id", h.id}, {"score", h.score}};
            if (req.with_metadata) hj["metadata"] = h.metadata;
            if (req.with_vector) hj["vector"] = h.vector;
            hits.push_back(std::move(hj));
        }
        c.res.json(200, {{"hits", hits}, {"plan", res.plan}, {"took_ms", std::round(took * 1000) / 1000}});
    });

    router_.add("POST", "/v1/collections/{name}/snapshot", Role::Admin, heavy, write, [this](Context& c) {
        auto col = collection(c);
        c.res.json(200, {{"lsn", col->snapshot()}});
    });
}

HttpResponse App::handle(HttpRequest req) {
    HttpResponse res;
    Context ctx{req, res};
    const auto m = router_.match(req.method, req.path, ctx.params);
    Handler handler;
    if (m.route) {
        ctx.route = m.route->pattern;
        ctx.required = m.route->role;
        ctx.heavy = m.route->heavy;
        ctx.write = m.route->write;
        handler = m.route->handler;
    } else if (!m.allowed.empty()) {
        std::string allow;
        for (const auto& a : m.allowed) allow += (allow.empty() ? "" : ", ") + a;
        handler = [allow, method = req.method](Context&) {
            HttpError e(405, "method_not_allowed", method + " is not allowed here");
            e.headers["Allow"] = allow;
            throw e;
        };
    } else {
        handler = [path = req.path](Context&) -> void { throw HttpError(404, "not_found", "no route for " + path); };
    }
    pipeline_.run(ctx, handler);
    return res;
}

}  // namespace hve::server
