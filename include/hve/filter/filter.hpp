#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace hve {

using Json = nlohmann::json;

// Bad filter or bad metadata from the user. The server turns this into HTTP 400.
struct FilterError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

// A parsed metadata filter.
//
// JSON form (Mongo style):
//   {}                                         matches everything
//   {"lang": "en"}                             equality (for list fields: "contains")
//   {"year": {"$gte": 2020, "$lt": 2025}}      several operators on one field = AND
//   {"tag": {"$in": ["rust", "go"]}}
//   {"draft": {"$exists": false}}
//   {"$or": [{...}, {...}]}, {"$and": [...]}, {"$not": {...}}
//   {"lang": "en", "year": {"$gt": 2020}}      several keys = AND
//
// Field operators: $eq $ne $gt $gte $lt $lte $in $nin $exists.
// Range operators take numbers only. $ne and $nin also match documents without the field.
struct FilterExpr {
    enum class Op { True, Eq, Ne, Gt, Gte, Lt, Lte, In, Nin, Exists, And, Or, Not };
    Op op = Op::True;
    std::string field;               // field operators only
    Json value;                      // operand (scalar, array for In/Nin, bool for Exists)
    std::vector<FilterExpr> children;  // And / Or / Not
};

// Throws FilterError with a message that names the field or operator at fault.
FilterExpr parse_filter(const Json& j);

// Checks that metadata is a flat object whose values are strings, numbers, booleans, or
// arrays of those. Throws FilterError otherwise.
void validate_metadata(const Json& meta);

// Evaluates a filter against one metadata object directly (no index). Used as the
// reference in tests and for small candidate sets.
bool matches(const Json& meta, const FilterExpr& f);

const char* to_string(FilterExpr::Op op);

}  // namespace hve
