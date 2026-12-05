// ANN benchmark runner for this engine (in-process).
//
//   hve_ann <data-dir> [--threads N] [--m 16] [--efc 200] [--ef 16,32,64,128,256,512] [--runs 3]
//
// <data-dir> is written by bench/prepare.py:
//   base.fvecs  query.fvecs  gt.ivecs  labels.u8  gt_f1.ivecs gt_f10.ivecs gt_f50.ivecs  meta.json
// Prints one JSON object per line (build, then one per ef / filter setting) on stdout.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "hve/hnsw/hnsw.hpp"

using namespace hve;
using Clock = std::chrono::steady_clock;

namespace {

struct Matrix {
    std::size_t rows = 0, dim = 0;
    std::vector<float> data;
    const float* row(std::size_t i) const { return data.data() + i * dim; }
};

// .fvecs / .ivecs: per row, int32 dim followed by dim values.
template <class T>
std::vector<std::vector<T>> read_vecs(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<std::vector<T>> out;
    std::int32_t d = 0;
    while (in.read(reinterpret_cast<char*>(&d), 4)) {
        std::vector<T> v(static_cast<std::size_t>(d));
        in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(d * sizeof(T)));
        out.push_back(std::move(v));
    }
    return out;
}

Matrix read_fvecs(const std::string& path) {
    auto rows = read_vecs<float>(path);
    Matrix m;
    m.rows = rows.size();
    m.dim = rows.empty() ? 0 : rows[0].size();
    m.data.reserve(m.rows * m.dim);
    for (auto& r : rows) m.data.insert(m.data.end(), r.begin(), r.end());
    return m;
}

std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(in), {}};
}

std::string read_text(const std::string& path) {
    std::ifstream in(path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const std::size_t i = std::min(v.size() - 1, static_cast<std::size_t>(p * static_cast<double>(v.size())));
    return v[i];
}

std::vector<std::size_t> parse_list(const std::string& s) {
    std::vector<std::size_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) out.push_back(std::stoul(tok));
    return out;
}

struct RunResult {
    double recall = 0, qps = 0, p50_ms = 0, p99_ms = 0;
};

// Runs every query once on one thread; returns recall@k and latency numbers.
template <class SearchFn>
RunResult run_queries(const Matrix& q, const std::vector<std::vector<int>>& gt, std::size_t k, SearchFn&& search) {
    std::vector<double> lat(q.rows);
    std::size_t found = 0;
    const auto t0 = Clock::now();
    for (std::size_t i = 0; i < q.rows; ++i) {
        const auto s = Clock::now();
        const std::vector<Hit> hits = search(std::span<const float>(q.row(i), q.dim));
        lat[i] = std::chrono::duration<double, std::milli>(Clock::now() - s).count();
        const auto& truth = gt[i];
        const std::size_t kk = std::min<std::size_t>(k, truth.size());
        for (const auto& h : hits) {
            if (std::find(truth.begin(), truth.begin() + static_cast<std::ptrdiff_t>(kk), static_cast<int>(h.id)) !=
                truth.begin() + static_cast<std::ptrdiff_t>(kk)) {
                ++found;
            }
        }
    }
    const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
    std::size_t denom = 0;
    for (const auto& t : gt) denom += std::min<std::size_t>(k, t.size());
    RunResult r;
    r.recall = denom ? static_cast<double>(found) / static_cast<double>(denom) : 1.0;
    r.qps = static_cast<double>(q.rows) / secs;
    r.p50_ms = percentile(lat, 0.50);
    r.p99_ms = percentile(lat, 0.99);
    return r;
}

// Median by QPS over `runs` runs, after one warm-up run.
template <class SearchFn>
RunResult measure(const Matrix& q, const std::vector<std::vector<int>>& gt, std::size_t k, std::size_t runs,
                  SearchFn&& search) {
    run_queries(q, gt, k, search);
    std::vector<RunResult> rs;
    for (std::size_t i = 0; i < runs; ++i) rs.push_back(run_queries(q, gt, k, search));
    std::sort(rs.begin(), rs.end(), [](const RunResult& a, const RunResult& b) { return a.qps < b.qps; });
    return rs[rs.size() / 2];
}

void print(const std::string& extra, const RunResult& r) {
    std::printf("{\"system\":\"hve\",%s,\"recall\":%.4f,\"qps\":%.1f,\"p50_ms\":%.4f,\"p99_ms\":%.4f}\n", extra.c_str(),
                r.recall, r.qps, r.p50_ms, r.p99_ms);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: hve_ann <data-dir> [--threads N] [--m 16] [--efc 200] [--ef list] [--runs 3]\n";
        return 2;
    }
    const std::string dir = argv[1];
    std::size_t threads = std::max(1u, std::thread::hardware_concurrency());
    HnswParams p;
    std::vector<std::size_t> efs = {16, 32, 64, 128, 256, 512};
    std::size_t runs = 3;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--threads") threads = std::stoul(v);
        else if (a == "--m") p.m = std::stoul(v), p.m0 = 2 * p.m;
        else if (a == "--efc") p.ef_construction = std::stoul(v);
        else if (a == "--ef") efs = parse_list(v);
        else if (a == "--runs") runs = std::stoul(v);
        else {
            std::cerr << "unknown option " << a << "\n";
            return 2;
        }
    }

    const std::string meta = read_text(dir + "/meta.json");
    const Metric metric = meta.find("\"cosine\"") != std::string::npos ? Metric::Cosine : Metric::L2;
    const Matrix base = read_fvecs(dir + "/base.fvecs");
    const Matrix queries = read_fvecs(dir + "/query.fvecs");
    const auto gt = read_vecs<int>(dir + "/gt.ivecs");
    const auto labels = read_bytes(dir + "/labels.u8");
    constexpr std::size_t k = 10;

    // Build with all threads.
    Hnsw index(base.dim, metric, p, base.rows);
    const Id first = index.reserve(base.rows);
    std::atomic<std::size_t> next{0};
    const auto b0 = Clock::now();
    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            for (std::size_t i; (i = next.fetch_add(1)) < base.rows;) {
                index.insert_reserved(first + static_cast<Id>(i), std::span<const float>(base.row(i), base.dim));
            }
        });
    }
    for (auto& t : pool) t.join();
    const double build_s = std::chrono::duration<double>(Clock::now() - b0).count();
    std::printf("{\"system\":\"hve\",\"kind\":\"build\",\"n\":%zu,\"dim\":%zu,\"threads\":%zu,\"build_s\":%.2f,\"memory_mb\":%.1f}\n",
                base.rows, base.dim, threads, build_s, static_cast<double>(index.memory_bytes()) / 1048576.0);
    std::fflush(stdout);

    // Unfiltered ef sweep, one search thread.
    for (std::size_t ef : efs) {
        const auto r = measure(queries, gt, k, runs, [&](std::span<const float> q) { return index.search(q, k, ef); });
        print("\"kind\":\"ann\",\"ef\":" + std::to_string(ef), r);
    }

    // Filtered search: label < pct keeps pct% of the points.
    for (int pct : {1, 10, 50}) {
        const auto fgt = read_vecs<int>(dir + "/gt_f" + std::to_string(pct) + ".ivecs");
        const Filter filter = [&labels, pct](Id id) { return labels[id] < pct; };
        std::vector<Id> allowed;
        for (std::size_t i = 0; i < labels.size(); ++i) {
            if (labels[i] < pct) allowed.push_back(static_cast<Id>(i));
        }
        for (std::size_t ef : {64, 128, 256}) {
            // Same widening rule as the engine's planner: ef / selectivity, capped at 1000.
            const double sel = static_cast<double>(allowed.size()) / static_cast<double>(base.rows);
            const std::size_t wide = std::min<std::size_t>(1000, std::max(ef, static_cast<std::size_t>(ef / std::max(sel, 1e-9))));
            const auto r = measure(queries, fgt, k, runs,
                                   [&](std::span<const float> q) { return index.search(q, k, wide, &filter); });
            print("\"kind\":\"filtered\",\"selectivity\":" + std::to_string(pct) + ",\"ef\":" + std::to_string(ef) +
                      ",\"method\":\"hnsw_filtered\"",
                  r);
        }
        // What the planner does for small filters: exact scan of the matching ids.
        const auto r = measure(queries, fgt, k, runs,
                               [&](std::span<const float> q) { return index.brute_force_ids(q, allowed, k); });
        print("\"kind\":\"filtered\",\"selectivity\":" + std::to_string(pct) + ",\"ef\":0,\"method\":\"brute_force\"", r);
    }
    return 0;
}
