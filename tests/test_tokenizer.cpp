#include <gtest/gtest.h>

#include <string>
#include <utility>
#include <vector>

#include "hve/textindex/tokenizer.hpp"

using namespace hve;

using Tokens = std::vector<std::string>;

TEST(Tokenizer, SplitsLowercasesAndDropsStopwords) {
    TokenizerOptions o;
    o.stem = false;
    EXPECT_EQ(tokenize("The Quick, brown FOX -- jumps!", o), (Tokens{"quick", "brown", "fox", "jumps"}));
    EXPECT_EQ(tokenize("", o), Tokens{});
    EXPECT_EQ(tokenize("   ...,,,  ", o), Tokens{});
    EXPECT_EQ(tokenize("the and of", o), Tokens{});
}

TEST(Tokenizer, KeepsNumbersAndUtf8Words) {
    TokenizerOptions o;
    o.stem = false;
    EXPECT_EQ(tokenize("gpt4 in 2024", o), (Tokens{"gpt4", "2024"}));
    EXPECT_EQ(tokenize("café naïve 東京", o), (Tokens{"café", "naïve", "東京"}));
}

TEST(Tokenizer, OptionsCanBeTurnedOff) {
    TokenizerOptions o;
    o.lowercase = false;
    o.remove_stopwords = false;
    o.stem = false;
    EXPECT_EQ(tokenize("The Cats", o), (Tokens{"The", "Cats"}));
    o.max_len = 3;
    EXPECT_EQ(tokenize("a abcd abc", o), (Tokens{"a", "abc"}));
}

TEST(Tokenizer, StemsByDefault) {
    EXPECT_EQ(tokenize("Connections connected connecting"), (Tokens{"connect", "connect", "connect"}));
    EXPECT_EQ(tokenize("indexing vectors quickly"), (Tokens{"index", "vector", "quickli"}));
}

// Examples from Porter's 1980 paper and the reference vocabulary.
TEST(Porter, PaperExamples) {
    const std::vector<std::pair<const char*, const char*>> cases = {
        {"caresses", "caress"},   {"ponies", "poni"},       {"ties", "ti"},
        {"caress", "caress"},     {"cats", "cat"},          {"feed", "feed"},
        {"agreed", "agre"},       {"plastered", "plaster"}, {"bled", "bled"},
        {"motoring", "motor"},    {"sing", "sing"},         {"conflated", "conflat"},
        {"troubled", "troubl"},   {"sized", "size"},        {"hopping", "hop"},
        {"tanned", "tan"},        {"falling", "fall"},      {"hissing", "hiss"},
        {"fizzed", "fizz"},       {"failing", "fail"},      {"filing", "file"},
        {"happy", "happi"},       {"sky", "sky"},           {"relational", "relat"},
        {"conditional", "condit"}, {"rational", "ration"},  {"valenci", "valenc"},
        {"hesitanci", "hesit"},   {"digitizer", "digit"},   {"conformabli", "conform"},
        {"radicalli", "radic"},   {"differentli", "differ"}, {"vileli", "vile"},
        {"analogousli", "analog"}, {"vietnamization", "vietnam"}, {"predication", "predic"},
        {"operator", "oper"},     {"feudalism", "feudal"},  {"decisiveness", "decis"},
        {"hopefulness", "hope"},  {"callousness", "callous"}, {"formaliti", "formal"},
        {"sensitiviti", "sensit"}, {"sensibiliti", "sensibl"}, {"triplicate", "triplic"},
        {"formative", "form"},    {"formalize", "formal"},  {"electriciti", "electr"},
        {"electrical", "electr"}, {"hopeful", "hope"},      {"goodness", "good"},
        {"revival", "reviv"},     {"allowance", "allow"},   {"inference", "infer"},
        {"airliner", "airlin"},   {"gyroscopic", "gyroscop"}, {"adjustable", "adjust"},
        {"defensible", "defens"}, {"irritant", "irrit"},    {"replacement", "replac"},
        {"adjustment", "adjust"}, {"dependent", "depend"},  {"adoption", "adopt"},
        {"homologou", "homolog"}, {"communism", "commun"},  {"activate", "activ"},
        {"angulariti", "angular"}, {"homologous", "homolog"}, {"effective", "effect"},
        {"bowdlerize", "bowdler"}, {"probate", "probat"},   {"rate", "rate"},
        {"cease", "ceas"},        {"controll", "control"},  {"roll", "roll"},
        {"generalizations", "gener"}, {"oscillators", "oscil"},
    };
    for (const auto& [in, want] : cases) EXPECT_EQ(porter_stem(in), want) << in;
}

TEST(Porter, LeavesShortAndNonAlphaWordsAlone) {
    EXPECT_EQ(porter_stem("is"), "is");
    EXPECT_EQ(porter_stem("a"), "a");
    EXPECT_EQ(porter_stem(""), "");
    EXPECT_EQ(porter_stem("gpt4"), "gpt4");
    EXPECT_EQ(porter_stem("Running"), "Running");  // not lowercase: untouched
}
