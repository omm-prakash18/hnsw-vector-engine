#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "hve/vecore/distance.hpp"

using namespace hve;

namespace {
std::vector<float> random_vec(std::mt19937& rng, std::size_t dim) {
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    std::vector<float> v(dim);
    for (auto& x : v) x = u(rng);
    return v;
}

void expect_close(float got, float want) {
    const float tol = 1e-4f * std::max(1.0f, std::abs(want));
    EXPECT_NEAR(got, want, tol);
}

// Plain double-precision reference.
double ref_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) s += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
    return s;
}
double ref_dot(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) s += double(a[i]) * b[i];
    return s;
}
}  // namespace

TEST(Distance, KnownValues) {
    const float a[] = {1, 2, 3};
    const float b[] = {4, 6, 3};
    EXPECT_FLOAT_EQ(l2_sq(a, b, 3), 25.0f);
    EXPECT_FLOAT_EQ(dot(a, b, 3), 25.0f);
    EXPECT_FLOAT_EQ(dot_distance(a, b, 3), -25.0f);
    EXPECT_FLOAT_EQ(l2_sq(a, a, 3), 0.0f);
}

// Every length from 1 to 300 hits the 16-wide, 8-wide and scalar tail paths.
TEST(Distance, ScalarAndSimdAgreeOnRandomInputs) {
    std::mt19937 rng(7);
    for (std::size_t dim = 1; dim <= 300; ++dim) {
        for (int rep = 0; rep < 5; ++rep) {
            auto a = random_vec(rng, dim);
            auto b = random_vec(rng, dim);
            const auto wl2 = static_cast<float>(ref_l2(a, b));
            const auto wdot = static_cast<float>(ref_dot(a, b));
            expect_close(l2_sq_scalar(a.data(), b.data(), dim), wl2);
            expect_close(l2_sq(a.data(), b.data(), dim), wl2);
            // Dot products can cancel to near zero, so compare against the magnitude of the terms.
            const float scale = static_cast<float>(std::sqrt(ref_dot(a, a) * ref_dot(b, b)));
            EXPECT_NEAR(dot_scalar(a.data(), b.data(), dim), wdot, 1e-4f * std::max(1.0f, scale));
            EXPECT_NEAR(dot(a.data(), b.data(), dim), wdot, 1e-4f * std::max(1.0f, scale));
        }
    }
}

#if defined(HVE_TEST_HAS_X86) || defined(_M_X64) || defined(__x86_64__)
TEST(Distance, Avx2MatchesScalarWhenAvailable) {
    if (!detail::cpu_has_avx2_fma()) GTEST_SKIP() << "CPU has no AVX2/FMA";
    std::mt19937 rng(11);
    for (std::size_t dim : {1u, 7u, 8u, 15u, 16u, 17u, 31u, 100u, 128u, 384u, 1536u}) {
        auto a = random_vec(rng, dim);
        auto b = random_vec(rng, dim);
        expect_close(detail::l2_sq_avx2(a.data(), b.data(), dim), l2_sq_scalar(a.data(), b.data(), dim));
        const float s = std::sqrt(dot_scalar(a.data(), a.data(), dim) * dot_scalar(b.data(), b.data(), dim));
        EXPECT_NEAR(detail::dot_avx2(a.data(), b.data(), dim), dot_scalar(a.data(), b.data(), dim),
                    1e-4f * std::max(1.0f, s));
    }
    EXPECT_EQ(active_simd(), SimdLevel::Avx2);
}
#endif

TEST(Distance, NormalizeGivesUnitLength) {
    std::mt19937 rng(3);
    auto v = random_vec(rng, 97);
    normalize(v.data(), v.size());
    EXPECT_NEAR(dot(v.data(), v.data(), v.size()), 1.0f, 1e-5f);

    std::vector<float> zero(10, 0.0f);
    normalize(zero.data(), zero.size());  // must not produce NaN
    for (float x : zero) EXPECT_EQ(x, 0.0f);
}

TEST(Distance, CosineDistance) {
    float a[] = {3, 4};
    float b[] = {6, 8};
    float c[] = {-4, 3};
    normalize(a, 2);
    normalize(b, 2);
    normalize(c, 2);
    EXPECT_NEAR(cosine_distance(a, b, 2), 0.0f, 1e-6f);  // same direction
    EXPECT_NEAR(cosine_distance(a, c, 2), 1.0f, 1e-6f);  // orthogonal
}

TEST(Distance, DistanceFnPicksMetric) {
    const float a[] = {1, 0};
    const float b[] = {0, 1};
    EXPECT_FLOAT_EQ(distance_fn(Metric::L2)(a, b, 2), 2.0f);
    EXPECT_FLOAT_EQ(distance_fn(Metric::Dot)(a, b, 2), 0.0f);
    EXPECT_FLOAT_EQ(distance_fn(Metric::Cosine)(a, b, 2), 1.0f);
}
