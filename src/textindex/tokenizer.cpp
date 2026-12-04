#include "hve/textindex/tokenizer.hpp"

#include <algorithm>
#include <string_view>
#include <unordered_set>

namespace hve {

namespace {

bool is_word_byte(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 0x80;
}

bool all_lower_alpha(std::string_view w) {
    return std::all_of(w.begin(), w.end(), [](char c) { return c >= 'a' && c <= 'z'; });
}

const std::unordered_set<std::string_view>& stopwords() {
    static const std::unordered_set<std::string_view> s = {
        "a",       "about",  "above", "after", "again",  "against", "all",     "am",    "an",
        "and",     "any",    "are",   "as",    "at",     "be",      "because", "been",  "before",
        "being",   "below",  "between", "both", "but",   "by",      "can",     "could", "did",
        "do",      "does",   "doing", "down",  "during", "each",    "few",     "for",   "from",
        "further", "had",    "has",   "have",  "having", "he",      "her",     "here",  "hers",
        "herself", "him",    "himself", "his", "how",    "i",       "if",      "in",    "into",
        "is",      "it",     "its",   "itself", "just",  "me",      "more",    "most",  "my",
        "myself",  "no",     "nor",   "not",   "now",    "of",      "off",     "on",    "once",
        "only",    "or",     "other", "our",   "ours",   "ourselves", "out",   "over",  "own",
        "same",    "she",    "should", "so",   "some",   "such",    "than",    "that",  "the",
        "their",   "theirs", "them",  "themselves", "then", "there", "these",  "they",  "this",
        "those",   "through", "to",   "too",   "under",  "until",   "up",      "very",  "was",
        "we",      "were",   "what",  "when",  "where",  "which",   "while",   "who",   "whom",
        "why",     "will",   "with",  "would", "you",    "your",    "yours",   "yourself",
        "yourselves"};
    return s;
}

}  // namespace

bool is_stopword(std::string_view word) { return stopwords().count(word) != 0; }

std::vector<std::string> tokenize(std::string_view text, const TokenizerOptions& opts) {
    std::vector<std::string> out;
    std::size_t i = 0;
    const std::size_t n = text.size();
    while (i < n) {
        while (i < n && !is_word_byte(static_cast<unsigned char>(text[i]))) ++i;
        const std::size_t start = i;
        while (i < n && is_word_byte(static_cast<unsigned char>(text[i]))) ++i;
        if (start == i) break;

        std::string w(text.substr(start, i - start));
        if (opts.lowercase) {
            for (char& c : w) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            }
        }
        if (opts.remove_stopwords && is_stopword(w)) continue;
        if (w.size() < opts.min_len || w.size() > opts.max_len) continue;
        if (opts.stem && all_lower_alpha(w)) w = porter_stem(w);
        out.push_back(std::move(w));
    }
    return out;
}

}  // namespace hve
