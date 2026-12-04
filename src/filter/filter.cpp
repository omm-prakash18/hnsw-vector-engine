#include "hve/filter/filter.hpp"

namespace hve {

namespace {

constexpr int kMaxDepth = 32;
using Op = FilterExpr::Op;

bool is_scalar(const Json& v) { return v.is_string() || v.is_number() || v.is_boolean(); }

std::string where(const std::string& field) { return field.empty() ? "" : " (field \"" + field + "\")"; }

FilterExpr field_op(Op op, const std::string& field, Json value) {
    FilterExpr e;
    e.op = op;
    e.field = field;
    e.value = std::move(value);
    return e;
}

FilterExpr parse_object(const Json& j, int depth);

FilterExpr parse_field(const std::string& field, const Json& v, int depth) {
    if (field.empty()) throw FilterError("empty field name");
    if (field[0] == '$') throw FilterError("unknown operator \"" + field + "\"");
    if (is_scalar(v)) return field_op(Op::Eq, field, v);
    if (v.is_null()) throw FilterError("null is not a valid filter value" + where(field));
    if (v.is_array()) {
        throw FilterError("arrays cannot be compared directly" + where(field) + "; use {\"$in\": [...]}");
    }
    // Operator object: {"$gte": 1, "$lt": 5}
    if (v.empty()) throw FilterError("empty operator object" + where(field));
    std::vector<FilterExpr> parts;
    for (auto it = v.begin(); it != v.end(); ++it) {
        const std::string& name = it.key();
        const Json& arg = it.value();
        Op op;
        if (name == "$eq") op = Op::Eq;
        else if (name == "$ne") op = Op::Ne;
        else if (name == "$gt") op = Op::Gt;
        else if (name == "$gte") op = Op::Gte;
        else if (name == "$lt") op = Op::Lt;
        else if (name == "$lte") op = Op::Lte;
        else if (name == "$in") op = Op::In;
        else if (name == "$nin") op = Op::Nin;
        else if (name == "$exists") op = Op::Exists;
        else throw FilterError("unknown operator \"" + name + "\"" + where(field));

        switch (op) {
            case Op::Eq:
            case Op::Ne:
                if (!is_scalar(arg)) throw FilterError(name + " needs a string, number or boolean" + where(field));
                break;
            case Op::Gt:
            case Op::Gte:
            case Op::Lt:
            case Op::Lte:
                if (!arg.is_number()) throw FilterError(name + " needs a number" + where(field));
                break;
            case Op::In:
            case Op::Nin:
                if (!arg.is_array()) throw FilterError(name + " needs an array" + where(field));
                for (const auto& x : arg) {
                    if (!is_scalar(x)) throw FilterError(name + " values must be strings, numbers or booleans" + where(field));
                }
                break;
            case Op::Exists:
                if (!arg.is_boolean()) throw FilterError("$exists needs true or false" + where(field));
                break;
            default:
                break;
        }
        parts.push_back(field_op(op, field, arg));
    }
    (void)depth;
    if (parts.size() == 1) return std::move(parts.front());
    FilterExpr e;
    e.op = Op::And;
    e.children = std::move(parts);
    return e;
}

FilterExpr parse_list(const std::string& name, const Json& v, int depth) {
    if (!v.is_array()) throw FilterError(name + " needs an array of filter objects");
    if (v.empty()) throw FilterError(name + " needs at least one filter");
    FilterExpr e;
    e.op = name == "$and" ? Op::And : Op::Or;
    for (const auto& c : v) e.children.push_back(parse_object(c, depth + 1));
    return e;
}

FilterExpr parse_object(const Json& j, int depth) {
    if (depth > kMaxDepth) throw FilterError("filter is nested too deeply (max " + std::to_string(kMaxDepth) + ")");
    if (!j.is_object()) throw FilterError("a filter must be a JSON object");
    if (j.empty()) return FilterExpr{};  // matches everything

    std::vector<FilterExpr> parts;
    for (auto it = j.begin(); it != j.end(); ++it) {
        const std::string& key = it.key();
        if (key == "$and" || key == "$or") {
            parts.push_back(parse_list(key, it.value(), depth));
        } else if (key == "$not") {
            FilterExpr e;
            e.op = Op::Not;
            e.children.push_back(parse_object(it.value(), depth + 1));
            parts.push_back(std::move(e));
        } else {
            parts.push_back(parse_field(key, it.value(), depth));
        }
    }
    if (parts.size() == 1) return std::move(parts.front());
    FilterExpr e;
    e.op = Op::And;
    e.children = std::move(parts);
    return e;
}

// Equality between a stored value and a filter operand. Numbers compare as doubles, so
// 2020 == 2020.0; strings, numbers and booleans never equal each other.
bool scalar_eq(const Json& a, const Json& b) {
    if (a.is_number() && b.is_number()) return a.get<double>() == b.get<double>();
    if (a.is_string() && b.is_string()) return a.get_ref<const std::string&>() == b.get_ref<const std::string&>();
    if (a.is_boolean() && b.is_boolean()) return a.get<bool>() == b.get<bool>();
    return false;
}

// Calls fn on every scalar stored in a field (one for scalars, each element for arrays).
template <class Fn>
bool any_value(const Json& meta, const std::string& field, Fn&& fn) {
    auto it = meta.find(field);
    if (it == meta.end()) return false;
    if (it->is_array()) {
        for (const auto& x : *it) {
            if (fn(x)) return true;
        }
        return false;
    }
    return fn(*it);
}

}  // namespace

FilterExpr parse_filter(const Json& j) { return parse_object(j, 0); }

void validate_metadata(const Json& meta) {
    if (meta.is_null()) return;  // no metadata
    if (!meta.is_object()) throw FilterError("metadata must be a JSON object");
    for (auto it = meta.begin(); it != meta.end(); ++it) {
        const auto& v = it.value();
        if (it.key().empty() || it.key()[0] == '$') {
            throw FilterError("metadata field names must not be empty or start with '$'");
        }
        if (is_scalar(v)) continue;
        if (v.is_array()) {
            for (const auto& x : v) {
                if (!is_scalar(x)) throw FilterError("metadata field \"" + it.key() + "\": arrays may only hold strings, numbers or booleans");
            }
            continue;
        }
        throw FilterError("metadata field \"" + it.key() + "\" must be a string, number, boolean or array of those");
    }
}

bool matches(const Json& meta, const FilterExpr& f) {
    switch (f.op) {
        case Op::True:
            return true;
        case Op::Eq:
            return any_value(meta, f.field, [&](const Json& x) { return scalar_eq(x, f.value); });
        case Op::Ne:
            return !any_value(meta, f.field, [&](const Json& x) { return scalar_eq(x, f.value); });
        case Op::Gt:
        case Op::Gte:
        case Op::Lt:
        case Op::Lte: {
            const double t = f.value.get<double>();
            return any_value(meta, f.field, [&](const Json& x) {
                if (!x.is_number()) return false;
                const double v = x.get<double>();
                switch (f.op) {
                    case Op::Gt: return v > t;
                    case Op::Gte: return v >= t;
                    case Op::Lt: return v < t;
                    default: return v <= t;
                }
            });
        }
        case Op::In:
        case Op::Nin: {
            const bool hit = any_value(meta, f.field, [&](const Json& x) {
                for (const auto& want : f.value) {
                    if (scalar_eq(x, want)) return true;
                }
                return false;
            });
            return f.op == Op::In ? hit : !hit;
        }
        case Op::Exists: {
            const bool has = meta.is_object() && meta.contains(f.field);
            return has == f.value.get<bool>();
        }
        case Op::And:
            for (const auto& c : f.children) {
                if (!matches(meta, c)) return false;
            }
            return true;
        case Op::Or:
            for (const auto& c : f.children) {
                if (matches(meta, c)) return true;
            }
            return false;
        case Op::Not:
            return !matches(meta, f.children.front());
    }
    return false;
}

const char* to_string(FilterExpr::Op op) {
    switch (op) {
        case Op::True: return "true";
        case Op::Eq: return "$eq";
        case Op::Ne: return "$ne";
        case Op::Gt: return "$gt";
        case Op::Gte: return "$gte";
        case Op::Lt: return "$lt";
        case Op::Lte: return "$lte";
        case Op::In: return "$in";
        case Op::Nin: return "$nin";
        case Op::Exists: return "$exists";
        case Op::And: return "$and";
        case Op::Or: return "$or";
        case Op::Not: return "$not";
    }
    return "?";
}

}  // namespace hve
