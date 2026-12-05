#include "hve/server/middleware.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <memory>
#include <mutex>
#include <random>
#include <unordered_map>

#include "hve/engine/errors.hpp"
#include "hve/server/sha256.hpp"

namespace hve::server {

void Pipeline::run(Context& ctx, const Handler& handler) const {
    // next(i) calls middleware i with a continuation that calls next(i + 1).
    std::function<void(std::size_t)> step = [&](std::size_t i) {
        if (i == chain_.size()) {
            handler(ctx);
            return;
        }
        chain_[i](ctx, [&step, i] { step(i + 1); });
    };
    step(0);
}

void write_error(Context& ctx, int status, const std::string& code, const std::string& message) {
    ctx.res.json(status, Json{{"error", {{"code", code}, {"message", message}, {"request_id", ctx.request_id}}}});
}

std::string uuid_v7() {
    thread_local std::mt19937_64 rng{std::random_device{}() ^ static_cast<std::uint64_t>(Clock::now().time_since_epoch().count())};
    const auto ms = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    std::uint8_t b[16];
    for (int i = 0; i < 6; ++i) b[i] = static_cast<std::uint8_t>(ms >> (8 * (5 - i)));
    const std::uint64_t r1 = rng(), r2 = rng();
    for (int i = 0; i < 2; ++i) b[6 + i] = static_cast<std::uint8_t>(r1 >> (8 * i));
    for (int i = 0; i < 8; ++i) b[8 + i] = static_cast<std::uint8_t>(r2 >> (8 * i));
    b[6] = static_cast<std::uint8_t>((b[6] & 0x0F) | 0x70);  // version 7
    b[8] = static_cast<std::uint8_t>((b[8] & 0x3F) | 0x80);  // RFC 4122 variant
    static const char* hex = "0123456789abcdef";
    std::string s;
    s.reserve(36);
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) s.push_back('-');
        s.push_back(hex[b[i] >> 4]);
        s.push_back(hex[b[i] & 15]);
    }
    return s;
}

namespace {

bool sane_request_id(const std::string& s) {
    if (s.empty() || s.size() > 128) return false;
    return std::all_of(s.begin(), s.end(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.';
    });
}

std::string utc_now() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[40];
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec, static_cast<int>(ms));
    return buf;
}

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

}  // namespace

namespace mw {

Middleware request_id() {
    return [](Context& ctx, const Next& next) {
        const std::string given = ctx.req.header("X-Request-Id");
        ctx.request_id = sane_request_id(given) ? given : uuid_v7();
        next();
        ctx.res.headers["X-Request-Id"] = ctx.request_id;
    };
}

Middleware access_log(LogSink sink) {
    return [sink = std::move(sink)](Context& ctx, const Next& next) {
        next();
        if (!sink) return;
        Json line{{"ts", utc_now()},
                  {"level", ctx.res.status >= 500 ? "error" : "info"},
                  {"msg", "request"},
                  {"request_id", ctx.request_id},
                  {"method", ctx.req.method},
                  {"path", ctx.req.path},
                  {"route", ctx.route},
                  {"status", ctx.res.status},
                  {"ms", std::round(seconds_since(ctx.start) * 1e5) / 100.0},
                  {"principal", ctx.principal},
                  {"remote", ctx.req.remote_addr}};
        sink(line.dump(-1, ' ', false, Json::error_handler_t::replace));
    };
}

Middleware metrics(Metrics& m) {
    return [&m](Context& ctx, const Next& next) {
        m.in_flight_add(1);
        struct Done {
            Metrics& m;
            ~Done() { m.in_flight_add(-1); }
        } done{m};
        next();
        m.observe(ctx.req.method, ctx.route, ctx.res.status, seconds_since(ctx.start));
    };
}

Middleware recover(LogSink sink) {
    return [sink = std::move(sink)](Context& ctx, const Next& next) {
        try {
            next();
        } catch (const HttpError& e) {
            write_error(ctx, e.status, e.code, e.what());
            for (const auto& [k, v] : e.headers) ctx.res.headers[k] = v;
        } catch (const NotFound& e) {
            write_error(ctx, 404, "not_found", e.what());
        } catch (const Conflict& e) {
            write_error(ctx, 409, "conflict", e.what());
        } catch (const Timeout& e) {
            write_error(ctx, 408, "timeout", e.what());
        } catch (const std::invalid_argument& e) {  // BadRequest, FilterError
            write_error(ctx, 400, "bad_request", e.what());
        } catch (const Json::exception& e) {  // a JSON value of the wrong type in the body
            write_error(ctx, 400, "bad_request", e.what());
        } catch (const std::exception& e) {
            if (sink) {
                sink(Json{{"ts", utc_now()}, {"level", "error"}, {"msg", "unhandled exception"},
                          {"request_id", ctx.request_id}, {"error", e.what()}}
                         .dump(-1, ' ', false, Json::error_handler_t::replace));
            }
            write_error(ctx, 500, "internal", "internal error");
        } catch (...) {
            write_error(ctx, 500, "internal", "internal error");
        }
    };
}

Middleware timeout(std::chrono::milliseconds limit) {
    return [limit](Context& ctx, const Next& next) {
        ctx.deadline = ctx.start + limit;
        next();
    };
}

Middleware body_limit(std::size_t max_bytes) {
    return [max_bytes](Context& ctx, const Next& next) {
        const std::string cl = ctx.req.header("Content-Length");
        bool too_big = ctx.req.body.size() > max_bytes;
        if (!cl.empty()) {
            try {
                too_big = too_big || std::stoull(cl) > max_bytes;
            } catch (...) {
                throw HttpError(400, "bad_request", "Content-Length is not a number");
            }
        }
        if (too_big) {
            throw HttpError(413, "payload_too_large", "request body is larger than " + std::to_string(max_bytes) + " bytes");
        }
        next();
    };
}

Middleware cors(std::vector<std::string> origins) {
    return [origins = std::move(origins)](Context& ctx, const Next& next) {
        const std::string origin = ctx.req.header("Origin");
        const bool any = std::find(origins.begin(), origins.end(), "*") != origins.end();
        const bool allowed = !origin.empty() && (any || std::find(origins.begin(), origins.end(), origin) != origins.end());
        if (ctx.req.method == "OPTIONS" && allowed && !ctx.req.header("Access-Control-Request-Method").empty()) {
            ctx.res.status = 204;
            ctx.res.body.clear();
            ctx.res.headers["Access-Control-Allow-Origin"] = any ? "*" : origin;
            ctx.res.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS";
            ctx.res.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type, X-Request-Id";
            ctx.res.headers["Access-Control-Max-Age"] = "600";
            if (!any) ctx.res.headers["Vary"] = "Origin";
            return;
        }
        next();
        if (allowed) {
            ctx.res.headers["Access-Control-Allow-Origin"] = any ? "*" : origin;
            ctx.res.headers["Access-Control-Expose-Headers"] = "X-Request-Id, Retry-After";
            if (!any) ctx.res.headers["Vary"] = "Origin";
        }
    };
}

Middleware auth(std::vector<ApiKey> keys) {
    return [keys = std::move(keys)](Context& ctx, const Next& next) {
        if (ctx.required == Role::None) {
            next();
            return;
        }
        if (keys.empty()) {  // auth off
            ctx.role = Role::Admin;
            next();
            return;
        }
        const std::string h = ctx.req.header("Authorization");
        const std::string prefix = "Bearer ";
        const ApiKey* found = nullptr;
        if (h.size() > prefix.size() && std::equal(prefix.begin(), prefix.end(), h.begin(), [](char a, char b) {
                return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
            })) {
            const std::string hash = sha256_hex(std::string_view(h).substr(prefix.size()));
            for (const auto& k : keys) {  // check every key so timing does not depend on which matched
                if (constant_time_equal(hash, k.sha256_hex) && !found) found = &k;
            }
        }
        if (!found) {
            HttpError e(401, "unauthorized", "missing or invalid API key");
            e.headers["WWW-Authenticate"] = "Bearer";
            throw e;
        }
        ctx.role = found->role;
        ctx.principal = found->name;
        if (static_cast<int>(ctx.role) < static_cast<int>(ctx.required)) {
            throw HttpError(403, "forbidden",
                            std::string("this needs the ") + to_string(ctx.required) + " role, the key has " + to_string(ctx.role));
        }
        next();
    };
}

namespace {
struct Buckets {
    struct Bucket {
        double tokens;
        Clock::time_point last;
    };
    std::mutex mu;
    std::unordered_map<std::string, Bucket> map;
};
}  // namespace

Middleware rate_limit(double read_rps, double write_rps, std::function<Clock::time_point()> now) {
    auto state = std::make_shared<Buckets>();
    return [=](Context& ctx, const Next& next) {
        const double rate = ctx.write ? write_rps : read_rps;
        if (rate <= 0 || ctx.required == Role::None) {
            next();
            return;
        }
        const double burst = std::max(1.0, rate);
        const std::string key = (ctx.write ? "w:" : "r:") + ctx.principal;
        double wait = 0;
        {
            std::lock_guard g(state->mu);
            if (state->map.size() > 100000) state->map.clear();  // bound memory under key churn
            const auto t = now();
            auto [it, fresh] = state->map.try_emplace(key, Buckets::Bucket{burst, t});
            auto& b = it->second;
            if (!fresh) {
                b.tokens = std::min(burst, b.tokens + std::chrono::duration<double>(t - b.last).count() * rate);
                b.last = t;
            }
            if (b.tokens >= 1.0) {
                b.tokens -= 1.0;
            } else {
                wait = (1.0 - b.tokens) / rate;
            }
        }
        if (wait > 0) {
            HttpError e(429, "rate_limited", "too many requests, slow down");
            e.headers["Retry-After"] = std::to_string(static_cast<long long>(std::ceil(wait)));
            throw e;
        }
        next();
    };
}

Middleware concurrency_limit(std::size_t max) {
    auto running = std::make_shared<std::atomic<std::size_t>>(0);
    return [=](Context& ctx, const Next& next) {
        if (!ctx.heavy) {
            next();
            return;
        }
        if (running->fetch_add(1) >= max) {
            running->fetch_sub(1);
            HttpError e(503, "overloaded", "server is busy, try again");
            e.headers["Retry-After"] = "1";
            throw e;
        }
        struct Release {
            std::atomic<std::size_t>& n;
            ~Release() { n.fetch_sub(1); }
        } release{*running};
        next();
    };
}

}  // namespace mw

}  // namespace hve::server
