#pragma once

#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "hve/engine/types.hpp"
#include "hve/filter/metadata_store.hpp"
#include "hve/storage/durable_hnsw.hpp"  // RecoveryReport
#include "hve/storage/snapshot.hpp"
#include "hve/storage/wal.hpp"

namespace hve {

// collection.json <-> CollectionConfig. config_from_json validates every field and throws
// BadRequest naming the bad one.
Json config_to_json(const CollectionConfig& cfg);
CollectionConfig config_from_json(const Json& j);

// One named collection: an HNSW graph, a BM25 index and a metadata store that are written
// together through one WAL and saved together in one snapshot.
//
//   <dir>/collection.json   config
//   <dir>/wal/              write-ahead log
//   <dir>/snapshot-<lsn>/   graph.bin, text.bin, meta.bin, ids.bin, MANIFEST
//
// Ids: users name points with strings; internally every version of a point gets a fresh
// dense Id. Ids are reserved in WAL order, so a bigger Id always means a later write. That
// rule makes concurrent writes and replay agree without a global lock:
//   - upsert: the point's string id maps to the largest Id written for it; an older version
//     that finishes late is tombstoned instead of mapped.
//   - delete: records the next Id at the time of the delete (a watermark); every version
//     below it is deleted, versions written later survive.
//
// Thread safety: all public methods may be called from many threads.
class Collection {
public:
    static std::unique_ptr<Collection> create(const std::filesystem::path& dir, CollectionConfig cfg,
                                              CollectionOptions opts = {});
    static std::unique_ptr<Collection> open(const std::filesystem::path& dir, CollectionOptions opts = {});
    ~Collection();
    Collection(const Collection&) = delete;
    Collection& operator=(const Collection&) = delete;

    struct UpsertResult {
        std::size_t upserted = 0;
        Lsn lsn = 0;
    };
    // Inserts or replaces points. Durable when it returns. Throws BadRequest / FilterError
    // for bad input (nothing is written then).
    UpsertResult upsert(std::vector<PointInput> points);

    // Deletes points by id; returns how many existed. Durable when it returns.
    std::size_t remove(const std::vector<std::string>& ids);

    std::optional<PointView> get(const std::string& id, bool with_vector) const;

    // Vector, keyword or hybrid search (see the planner in collection.cpp).
    // Scores are "higher is better": cosine similarity for cosine, the inner product for dot,
    // minus the squared distance for L2, the BM25 score for keyword-only, and the fused
    // score for hybrid searches.
    SearchResult search(const SearchRequest& req) const;

    Lsn snapshot();
    CollectionStats stats() const;
    const CollectionConfig& config() const { return cfg_; }
    const RecoveryReport& recovery() const { return recovery_; }

    // Joins the text a point carries into one string for BM25.
    std::string join_text(const Json& text) const;

private:
    Collection() = default;
    void load_state(const std::filesystem::path& dir, Lsn& base);
    void apply(const Record& r);
    void apply_upsert(Id first, const std::vector<PointInput>& points, const std::vector<std::string>& texts);
    std::size_t apply_delete(std::uint64_t watermark, const std::vector<std::string>& ids);
    void retire_locked(Id id);
    void maybe_auto_snapshot();
    void check_ok() const;
    void validate(const std::vector<PointInput>& points) const;

    std::filesystem::path dir_;
    CollectionConfig cfg_;
    CollectionOptions opts_;
    RecoveryReport recovery_;

    std::unique_ptr<Hnsw> hnsw_;  // internally thread-safe
    std::unique_ptr<Wal> wal_;

    // Guards everything below (text index, metadata, id maps).
    mutable std::shared_mutex state_mu_;
    std::unique_ptr<InvertedIndex> text_;
    std::unique_ptr<MetadataStore> meta_;
    std::unordered_map<std::string, Id> id_of_;     // live string id -> current Id
    std::vector<std::string> name_of_;              // Id -> string id ("" = not live)
    std::unordered_map<std::string, std::uint64_t> deleted_below_;  // delete watermarks

    std::shared_mutex write_mu_;  // shared: writers, exclusive: snapshot
    std::mutex order_mu_;         // reserve ids + write WAL in one order
    std::mutex snapshot_mu_;      // one snapshot at a time
    std::atomic<bool> failed_{false};
    std::atomic<std::size_t> ops_since_snapshot_{0};
    std::atomic<Lsn> last_snapshot_lsn_{0};
};

}  // namespace hve
