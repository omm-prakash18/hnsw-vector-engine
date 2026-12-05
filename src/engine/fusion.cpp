#include "hve/engine/fusion.hpp"

#include <algorithm>
#include <unordered_map>

namespace hve {

namespace {

std::vector<ScoredId> top_of(const std::unordered_map<Id, double>& acc, std::size_t top) {
    std::vector<ScoredId> out;
    out.reserve(acc.size());
    for (const auto& [id, s] : acc) out.push_back({id, static_cast<float>(s)});
    auto better = [](const ScoredId& a, const ScoredId& b) {
        return a.score != b.score ? a.score > b.score : a.id < b.id;
    };
    const std::size_t take = std::min(top, out.size());
    std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(take), out.end(), better);
    out.resize(take);
    return out;
}

void add_normalised(std::unordered_map<Id, double>& acc, const std::vector<ScoredId>& hits, double weight) {
    if (hits.empty() || weight == 0) return;
    auto [lo, hi] = std::minmax_element(hits.begin(), hits.end(),
                                        [](const ScoredId& a, const ScoredId& b) { return a.score < b.score; });
    const double min = lo->score, span = double(hi->score) - min;
    for (const auto& h : hits) {
        const double norm = span > 0 ? (double(h.score) - min) / span : 1.0;
        acc[h.id] += weight * norm;
    }
}

}  // namespace

std::vector<ScoredId> rrf_fuse(const std::vector<std::vector<ScoredId>>& lists, double k, std::size_t top) {
    std::unordered_map<Id, double> acc;
    for (const auto& list : lists) {
        for (std::size_t r = 0; r < list.size(); ++r) acc[list[r].id] += 1.0 / (k + double(r + 1));
    }
    return top_of(acc, top);
}

std::vector<ScoredId> weighted_fuse(const std::vector<ScoredId>& vector_hits,
                                    const std::vector<ScoredId>& text_hits, double alpha, std::size_t top) {
    std::unordered_map<Id, double> acc;
    add_normalised(acc, vector_hits, alpha);
    add_normalised(acc, text_hits, 1.0 - alpha);
    // Make sure every candidate appears even when its weight was 0.
    for (const auto& h : vector_hits) acc.try_emplace(h.id, 0.0);
    for (const auto& h : text_hits) acc.try_emplace(h.id, 0.0);
    return top_of(acc, top);
}

}  // namespace hve
