#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "hve/server/config.hpp"
#include "hve/server/http.hpp"
#include "hve/server/metrics.hpp"

namespace hve::server {

using Clock = std::chrono::steady_clock;

// Everything one request carries through the chain. The router fills in the route fields
// before the chain runs, so middleware such as Auth and RateLimit know what is being called.
struct Context {
    HttpRequest& req;
    HttpResponse& res;

    std::string request_id;
    std::string route = "unmatched";  // the route pattern, used as the metrics label
    Role required = Role::Read;       // role the route needs (None = public)
    bool heavy = false;               // counts against the concurrency limit
    bool write = false;               // write budget for rate limiting
    std::map<std::string, std::string> params;  // {name} parts of the path

    Role role = Role::None;            // set by Auth
    std::string principal = "anonymous";  // API key name, never the key
    Clock::time_point start = Clock::now();
    std::optional<Clock::time_point> deadline;  // set by Timeout
};

using Next = std::function<void()>;
using Middleware = std::function<void(Context&, const Next&)>;
using Handler = std::function<void(Context&)>;
using LogSink = std::function<void(const std::string&)>;  // one JSON line per call

// Runs middleware in the order they were added, then the handler.
class Pipeline {
public:
    void add(Middleware m) { chain_.push_back(std::move(m)); }
    void run(Context& ctx, const Handler& handler) const;
    std::size_t size() const { return chain_.size(); }

private:
    std::vector<Middleware> chain_;
};

// Writes {"error":{"code","message","request_id"}}.
void write_error(Context& ctx, int status, const std::string& code, const std::string& message);

// A new UUIDv7 (time-ordered) like "0192f3c1-7a2b-7c4d-8e5f-0123456789ab".
std::string uuid_v7();

namespace mw {

// Takes X-Request-Id from the client if it is sane (<=128 chars of [A-Za-z0-9-_.]),
// otherwise makes a UUIDv7; echoes it back in the response.
Middleware request_id();
// One JSON line per request: time, request id, method, path, route, status, ms, principal.
Middleware access_log(LogSink sink);
// Request counters, latency histogram and in-flight gauge.
Middleware metrics(Metrics& m);
// Turns exceptions into JSON errors: HttpError -> its status, BadRequest/FilterError/bad JSON
// -> 400, NotFound -> 404, Conflict -> 409, Timeout -> 408, anything else -> 500 (logged,
// the message is not sent to the client).
Middleware recover(LogSink sink);
// Sets the request deadline that searches respect.
Middleware timeout(std::chrono::milliseconds limit);
// 413 if the body (or Content-Length) is bigger than the limit.
Middleware body_limit(std::size_t max_bytes);
// CORS for the listed origins ("*" = any). Answers preflight OPTIONS with 204.
Middleware cors(std::vector<std::string> origins);
// Bearer API keys, compared as SHA-256 hashes in constant time. 401 without a valid key,
// 403 if the key's role is too low. With no keys configured, every caller is admin.
Middleware auth(std::vector<ApiKey> keys);
// Token bucket per principal, separate read and write budgets (burst = 1 second's worth).
// 429 with Retry-After when empty. A rate of 0 means unlimited.
Middleware rate_limit(double read_rps, double write_rps, std::function<Clock::time_point()> now = Clock::now);
// 503 with Retry-After when more than `max` heavy requests run at once.
Middleware concurrency_limit(std::size_t max);

}  // namespace mw

}  // namespace hve::server
