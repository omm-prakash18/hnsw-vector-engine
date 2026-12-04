#pragma once

#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <vector>

#include "hve/hnsw/hnsw.hpp"
#include "hve/storage/snapshot.hpp"
#include "hve/storage/wal.hpp"

namespace hve {

struct DurableOptions {
    WalOptions wal;
    std::size_t keep_snapshots = 2;  // older ones are the fallback if the newest is damaged
};

struct RecoveryReport {
    Lsn snapshot_lsn = 0;                  // 0 = started from an empty index
    std::size_t replayed_records = 0;      // WAL records applied on top of the snapshot
    std::uint64_t truncated_bytes = 0;     // torn WAL tail that was cut off
    std::vector<std::string> skipped_snapshots;  // damaged snapshots that were passed over
};

// An HNSW index whose writes survive crashes.
//
//   <dir>/index.conf        dim, metric, HNSW parameters
//   <dir>/wal/*.log         write-ahead log
//   <dir>/snapshot-<lsn>/   full copies of the index (graph.bin + MANIFEST)
//
// Write path: reserve ids -> write one WAL record for the batch -> wait until it is on disk
// -> insert into the graph -> return. Ids are reserved in the same order as LSNs, so replaying
// the WAL rebuilds exactly the same id -> vector mapping.
//
// Recovery: newest valid snapshot + every WAL record after it.
class DurableHnsw {
public:
    // Opens or creates the index in `dir`. For an existing index, `dim` and `metric` must
    // match what is stored, and the stored HNSW parameters are used.
    static std::unique_ptr<DurableHnsw> open(const std::filesystem::path& dir, std::size_t dim,
                                             Metric metric, HnswParams params = {},
                                             DurableOptions opts = {});
    ~DurableHnsw();

    // Durable once these return. Thread-safe.
    Id insert(std::span<const float> vec);
    std::vector<Id> insert_batch(const std::vector<std::vector<float>>& vecs);
    std::size_t remove(const std::vector<Id>& ids);  // returns how many were newly deleted

    std::vector<Hit> search(std::span<const float> query, std::size_t k, std::size_t ef = 0,
                            const Filter* filter = nullptr) const {
        return index_->search(query, k, ef, filter);
    }

    // Writes a snapshot of everything applied so far, then drops WAL segments and snapshots
    // that are no longer needed. Writers wait while the graph is being saved; searches do not.
    Lsn snapshot();

    const Hnsw& index() const { return *index_; }
    const RecoveryReport& recovery() const { return recovery_; }
    Lsn last_lsn() const { return wal_->last_lsn(); }
    std::vector<std::filesystem::path> wal_segments() const { return wal_->segments(); }

private:
    DurableHnsw() = default;
    void apply(const Record& r);
    void check_ok() const;

    std::filesystem::path dir_;
    DurableOptions opts_;
    std::unique_ptr<Hnsw> index_;
    std::unique_ptr<Wal> wal_;
    RecoveryReport recovery_;

    std::shared_mutex write_mu_;  // shared: writers, exclusive: snapshot
    std::mutex order_mu_;         // makes id order == LSN order
    std::atomic<bool> failed_{false};
};

}  // namespace hve
