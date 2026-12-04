#include "hve/vecore/distance.hpp"

#include <cmath>

namespace hve {

float l2_sq_scalar(const float* a, const float* b, std::size_t dim) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    std::size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const float d0 = a[i] - b[i], d1 = a[i + 1] - b[i + 1];
        const float d2 = a[i + 2] - b[i + 2], d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        s0 += d * d;
    }
    return (s0 + s1) + (s2 + s3);
}

float dot_scalar(const float* a, const float* b, std::size_t dim) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    std::size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < dim; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

namespace {

struct Dispatch {
    SimdLevel level;
    DistanceFn l2;
    DistanceFn dot;
};

Dispatch pick() {
#if defined(HVE_X86)
    if (detail::cpu_has_avx2_fma()) {
        return {SimdLevel::Avx2, &detail::l2_sq_avx2, &detail::dot_avx2};
    }
#endif
    return {SimdLevel::Scalar, &l2_sq_scalar, &dot_scalar};
}

const Dispatch& dispatch() {
    static const Dispatch d = pick();  // thread-safe one-time init
    return d;
}

}  // namespace

float l2_sq(const float* a, const float* b, std::size_t dim) { return dispatch().l2(a, b, dim); }

float dot(const float* a, const float* b, std::size_t dim) { return dispatch().dot(a, b, dim); }

float dot_distance(const float* a, const float* b, std::size_t dim) { return -dot(a, b, dim); }

float cosine_distance(const float* a, const float* b, std::size_t dim) {
    return 1.0f - dot(a, b, dim);
}

void normalize(float* v, std::size_t dim) {
    const float n2 = dot_scalar(v, v, dim);
    if (n2 <= 0.0f) return;
    const float inv = 1.0f / std::sqrt(n2);
    for (std::size_t i = 0; i < dim; ++i) v[i] *= inv;
}

DistanceFn distance_fn(Metric metric) {
    switch (metric) {
        case Metric::L2:
            return dispatch().l2;
        case Metric::Cosine:
            return &cosine_distance;
        case Metric::Dot:
            return &dot_distance;
    }
    return dispatch().l2;
}

SimdLevel active_simd() { return dispatch().level; }

std::string_view to_string(SimdLevel level) {
    return level == SimdLevel::Avx2 ? "avx2" : "scalar";
}

std::string_view to_string(Metric metric) {
    switch (metric) {
        case Metric::L2:
            return "l2";
        case Metric::Cosine:
            return "cosine";
        case Metric::Dot:
            return "dot";
    }
    return "unknown";
}

}  // namespace hve
