#include "hve/server/metrics.hpp"

#include <sstream>

namespace hve::server {

namespace {
std::string escape(const std::string& v) {
    std::string out;
    for (char c : v) {
        if (c == '\\' || c == '"') out.push_back('\\');
        if (c == '\n') {
            out += "\\n";
            continue;
        }
        out.push_back(c);
    }
    return out;
}
}  // namespace

void Metrics::observe(const std::string& method, const std::string& route, int status, double seconds) {
    std::lock_guard g(mu_);
    ++requests_[{method, route, status}];
    Histogram& h = latency_[route];
    ++h.count;
    h.sum += seconds;
    for (std::size_t i = 0; i < kBuckets.size(); ++i) {
        if (seconds <= kBuckets[i]) {
            ++h.buckets[i];
            break;
        }
    }
}

void Metrics::set_collector(std::function<std::string()> f) {
    std::lock_guard g(mu_);
    collector_ = std::move(f);
}

std::uint64_t Metrics::count(const std::string& method, const std::string& route, int status) const {
    std::lock_guard g(mu_);
    auto it = requests_.find({method, route, status});
    return it == requests_.end() ? 0 : it->second;
}

std::string Metrics::render() const {
    std::ostringstream o;
    std::function<std::string()> collector;
    {
        std::lock_guard g(mu_);
        collector = collector_;
        o << "# HELP hve_http_requests_total HTTP requests by method, route and status.\n"
          << "# TYPE hve_http_requests_total counter\n";
        for (const auto& [key, n] : requests_) {
            const auto& [method, route, status] = key;
            o << "hve_http_requests_total{method=\"" << escape(method) << "\",route=\"" << escape(route)
              << "\",status=\"" << status << "\"} " << n << "\n";
        }
        o << "# HELP hve_http_request_duration_seconds Request latency.\n"
          << "# TYPE hve_http_request_duration_seconds histogram\n";
        for (const auto& [route, h] : latency_) {
            std::uint64_t cum = 0;
            for (std::size_t i = 0; i < kBuckets.size(); ++i) {
                cum += h.buckets[i];
                o << "hve_http_request_duration_seconds_bucket{route=\"" << escape(route) << "\",le=\"" << kBuckets[i]
                  << "\"} " << cum << "\n";
            }
            o << "hve_http_request_duration_seconds_bucket{route=\"" << escape(route) << "\",le=\"+Inf\"} " << h.count
              << "\n";
            o << "hve_http_request_duration_seconds_sum{route=\"" << escape(route) << "\"} " << h.sum << "\n";
            o << "hve_http_request_duration_seconds_count{route=\"" << escape(route) << "\"} " << h.count << "\n";
        }
    }
    o << "# HELP hve_http_requests_in_flight Requests being handled right now.\n"
      << "# TYPE hve_http_requests_in_flight gauge\n"
      << "hve_http_requests_in_flight " << in_flight_.load() << "\n";
    if (collector) o << collector();
    return o.str();
}

}  // namespace hve::server
