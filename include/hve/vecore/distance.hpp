#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace hve {

using Id = std::uint32_t;

enum class Metric { L2, Cosine, Dot };

// Smaller is always better, for every metric.
using DistanceFn = float (*)(const float* a, const float* b, std::size_t dim);

enum class SimdLevel { Scalar, Avx2 };

// ---- plain functions (always available) ----
float l2_sq_scalar(const float* a, const float* b, std::size_t dim);
float dot_scalar(const float* a, const float* b, std::size_t dim);

// ---- best available implementation (picked once at startup) ----
float l2_sq(const float* a, const float* b, std::size_t dim);
float dot(const float* a, const float* b, std::size_t dim);

// -dot(a, b): turns "bigger inner product" into "smaller distance".
float dot_distance(const float* a, const float* b, std::size_t dim);

// 1 - dot(a, b). Only valid when both vectors are unit length.
float cosine_distance(const float* a, const float* b, std::size_t dim);

// Scales v to unit length. A zero vector is left unchanged.
void normalize(float* v, std::size_t dim);

DistanceFn distance_fn(Metric metric);

SimdLevel active_simd();
std::string_view to_string(SimdLevel level);
std::string_view to_string(Metric metric);

namespace detail {
bool cpu_has_avx2_fma();
// Defined only on x86 builds (see CMakeLists.txt).
float l2_sq_avx2(const float* a, const float* b, std::size_t dim);
float dot_avx2(const float* a, const float* b, std::size_t dim);
}  // namespace detail

}  // namespace hve
