// Micro-benchmarks: distance kernels and HNSW search.
// Build with -DHVE_BUILD_BENCH=ON, run: build/hve_bench (or build/Release/hve_bench.exe)
#include <benchmark/benchmark.h>

#include <memory>
#include <random>
#include <vector>

#include "hve/hnsw/hnsw.hpp"

using namespace hve;

namespace {
std::vector<float> rand_vec(std::mt19937& rng, std::size_t dim) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> v(dim);
    for (auto& x : v) x = u(rng);
    return v;
}
}  // namespace

static void BM_L2Scalar(benchmark::State& s) {
    std::mt19937 rng(1);
    const auto dim = static_cast<std::size_t>(s.range(0));
    auto a = rand_vec(rng, dim), b = rand_vec(rng, dim);
    for (auto _ : s) benchmark::DoNotOptimize(l2_sq_scalar(a.data(), b.data(), dim));
    s.SetItemsProcessed(s.iterations());
}
BENCHMARK(BM_L2Scalar)->Arg(128)->Arg(384)->Arg(768)->Arg(1536);

static void BM_L2Best(benchmark::State& s) {
    std::mt19937 rng(1);
    const auto dim = static_cast<std::size_t>(s.range(0));
    auto a = rand_vec(rng, dim), b = rand_vec(rng, dim);
    for (auto _ : s) benchmark::DoNotOptimize(l2_sq(a.data(), b.data(), dim));
    s.SetItemsProcessed(s.iterations());
    s.SetLabel(std::string(to_string(active_simd())));
}
BENCHMARK(BM_L2Best)->Arg(128)->Arg(384)->Arg(768)->Arg(1536);

static void BM_HnswSearch(benchmark::State& s) {
    constexpr std::size_t kDim = 128, kN = 50000;
    static std::unique_ptr<Hnsw> index;
    static std::vector<std::vector<float>> queries;
    if (!index) {
        std::mt19937 rng(2);
        index = std::make_unique<Hnsw>(kDim, Metric::L2, HnswParams{}, kN);
        for (std::size_t i = 0; i < kN; ++i) index->insert(rand_vec(rng, kDim));
        for (int i = 0; i < 1000; ++i) queries.push_back(rand_vec(rng, kDim));
    }
    const auto ef = static_cast<std::size_t>(s.range(0));
    std::size_t i = 0;
    for (auto _ : s) {
        benchmark::DoNotOptimize(index->search(queries[i++ % queries.size()], 10, ef));
    }
    s.SetItemsProcessed(s.iterations());
}
BENCHMARK(BM_HnswSearch)->Arg(16)->Arg(64)->Arg(256)->Unit(benchmark::kMicrosecond);
