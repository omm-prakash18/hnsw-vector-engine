#pragma once

#include <functional>
#include <istream>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include <roaring.hh>

#include "hve/filter/filter.hpp"
#include "hve/vecore/distance.hpp"

namespace hve {

using Bitmap = roaring::Roaring;

// Metadata per id plus the indexes that make filters fast:
//
//   keyword index   (field, string/bool value) -> bitmap of ids      ($eq, $in on text/bools)
//   numeric index   field -> sorted map value -> bitmap of ids        ($eq and ranges on numbers)
//   exists index    field -> bitmap of ids that have the field        ($exists)
//   all             bitmap of every live id                           ($ne, $nin, $not)
//
// evaluate() turns a filter into one bitmap: AND = intersection, OR = union, NOT = all minus.
// Array fields are indexed once per element, so {"tags": "rust"} means "tags contains rust".
// Numbers are compared as doubles (integers above 2^53 lose precision).
//
// Not internally synchronised: callers use a shared_mutex (many readers or one writer).
class MetadataStore {
public:
    // Sets (replaces) the metadata of `id`. A null Json stores the id with no fields.
    // Throws FilterError if the metadata is not flat (see validate_metadata).
    void set(Id id, const Json& meta);
    bool remove(Id id);
    bool contains(Id id) const { return all_.contains(id); }
    // nullptr if the id is not present.
    const Json* get(Id id) const;

    Bitmap evaluate(const FilterExpr& f) const;
    // Share of live ids that match, 0..1 (1 for an empty store).
    double selectivity(const FilterExpr& f) const;
    // A callback for Hnsw::search / InvertedIndex::search. The bitmap is computed once and
    // owned by the returned function.
    std::function<bool(Id)> as_filter(const FilterExpr& f) const;

    std::size_t size() const { return static_cast<std::size_t>(all_.cardinality()); }
    const Bitmap& all() const { return all_; }

    void save(std::ostream& out) const;
    static std::unique_ptr<MetadataStore> load(std::istream& in);

private:
    void index_value(Id id, const std::string& field, const Json& v);
    void unindex(Id id, const Json& meta);
    Bitmap eq(const std::string& field, const Json& v) const;
    Bitmap range(const std::string& field, FilterExpr::Op op, double t) const;

    static std::string keyword_key(const std::string& field, const Json& v);

    std::unordered_map<Id, Json> docs_;
    std::unordered_map<std::string, Bitmap> keyword_;
    std::unordered_map<std::string, std::map<double, Bitmap>> numeric_;
    std::unordered_map<std::string, Bitmap> exists_;
    Bitmap all_;
};

}  // namespace hve
