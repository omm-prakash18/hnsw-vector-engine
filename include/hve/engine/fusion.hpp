#pragma once

#include <cstddef>
#include <vector>

#include "hve/textindex/inverted_index.hpp"  // ScoredId

namespace hve {

// Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank(d)), rank from 1.
// Only ranks matter, so lists with different score scales combine cleanly.
// Result: best first, ties broken by smaller id, at most `top` entries.
std::vector<ScoredId> rrf_fuse(const std::vector<std::vector<ScoredId>>& lists, double k,
                               std::size_t top);

// Min-max normalises each list to [0, 1] (all-equal lists become 1), then
// score = alpha * vector + (1 - alpha) * text; a missing side counts as 0.
std::vector<ScoredId> weighted_fuse(const std::vector<ScoredId>& vector_hits,
                                    const std::vector<ScoredId>& text_hits, double alpha,
                                    std::size_t top);

}  // namespace hve
