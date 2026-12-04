#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace hve {

struct TokenizerOptions {
    bool lowercase = true;
    bool remove_stopwords = true;  // small English stop-word list
    bool stem = true;              // Porter stemmer, applied to plain a-z words only
    std::size_t min_len = 1;
    std::size_t max_len = 64;      // longer tokens are dropped (ids, hashes, junk)
};

// Splits text into search terms.
//
// A word is a run of ASCII letters/digits or any non-ASCII byte, so UTF-8 words in other
// languages stay whole (they are not lowercased or stemmed). Everything else separates
// words. Steps: split -> lowercase (ASCII) -> drop stop words -> drop by length -> stem.
std::vector<std::string> tokenize(std::string_view text, const TokenizerOptions& opts = {});

bool is_stopword(std::string_view word);

// The Porter (1980) stemming algorithm. Input must be lowercase a-z; other words are
// returned unchanged. "connections" -> "connect", "generalizations" -> "gener".
std::string porter_stem(std::string_view word);

}  // namespace hve
