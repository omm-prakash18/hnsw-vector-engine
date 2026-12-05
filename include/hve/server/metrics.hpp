#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <tuple>

namespace hve::server {

// Request counters and latency histograms in Prometheus text format (no client library).
//
//   hve_http_requests_total{method,route,status}
//   hve_http_request_duration_seconds_bucket{route,le} / _sum / _count
//   hve_http_requests_in_flight
// plus any lines an extra "collector" callback adds (e.g. points per collection).
class Metrics {
public:
    static constexpr std::array<double, 12> kBuckets = {0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025,
                                                        0.05,   0.1,   0.25,   0.5,   1.0,  5.0};

    void observe(const std::string& method, const std::string& route, int status, double seconds);
    void in_flight_add(int d) { in_flight_ += d; }
    void set_collector(std::function<std::string()> f);
    std::string render() const;
    std::uint64_t count(const std::string& method, const std::string& route, int status) const;

private:
    struct Histogram {
        std::array<std::uint64_t, kBuckets.size()> buckets{};  // not cumulative; summed on render
        std::uint64_t count = 0;
        double sum = 0;
    };
    mutable std::mutex mu_;
    std::map<std::tuple<std::string, std::string, int>, std::uint64_t> requests_;
    std::map<std::string, Histogram> latency_;
    std::atomic<int> in_flight_{0};
    std::function<std::string()> collector_;
};

}  // namespace hve::server
