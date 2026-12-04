#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "hve/storage/file.hpp"

namespace hve {

using Lsn = std::uint64_t;  // log sequence number, starts at 1, no gaps

enum class RecordType : std::uint8_t {
    Upsert = 1,
    Delete = 2,
    CreateCollection = 3,
    DropCollection = 4,
};

struct Record {
    Lsn lsn = 0;
    RecordType type = RecordType::Upsert;
    std::string payload;
};

enum class SyncPolicy {
    Always,       // fsync after every record: safest, slowest
    GroupCommit,  // writers that arrive close together share one fsync (default)
    Never,        // leave it to the OS: survives a process crash, not a power loss
};

struct WalOptions {
    SyncPolicy sync = SyncPolicy::GroupCommit;
    std::chrono::microseconds group_commit_window{1000};
    std::uint64_t segment_bytes = 64ull << 20;
};

class Wal;

struct WalOpenResult {
    std::unique_ptr<Wal> wal;
    std::vector<Record> records;       // every valid record, in LSN order
    std::uint64_t truncated_bytes = 0;  // size of the torn tail that was cut off
};

// Write-ahead log split into segment files named after their first LSN:
//   wal/00000000000000000001.log, wal/00000000000000004711.log, ...
// Record layout (little-endian):
//   u32 payload_len | u32 crc32c(lsn..payload) | u64 lsn | u8 type | payload
//
// A bad checksum or a cut-off record at the end of the LAST segment is a torn write from a
// crash: it is cut off and replay stops there. The same damage in an older segment means
// real corruption and opening fails with CorruptionError.
class Wal {
public:
    static constexpr std::size_t kHeaderSize = 4 + 4 + 8 + 1;

    static WalOpenResult open(const std::filesystem::path& dir, WalOptions opts = {});
    ~Wal();  // syncs and closes (clean shutdown)
    Wal(const Wal&) = delete;
    Wal& operator=(const Wal&) = delete;

    // Writes one record and returns its LSN. The bytes are in the OS but not yet
    // guaranteed on disk (except with SyncPolicy::Always); call wait_durable() for that.
    Lsn write(RecordType type, std::string_view payload);

    // Blocks until every record up to `lsn` is on disk. With GroupCommit, a caller waits up
    // to group_commit_window for someone else's fsync before doing one itself.
    void wait_durable(Lsn lsn);

    // write() + wait_durable().
    Lsn append(RecordType type, std::string_view payload);

    void sync();
    void rotate();  // starts a new segment (no-op if the active one is empty)

    // Deletes whole segments whose records all have LSN <= `lsn`. Never deletes the
    // active segment. Returns the number of segments removed.
    std::size_t truncate_through(Lsn lsn);

    // Used after loading a snapshot newer than the log: the next record gets LSN > `lsn`.
    // Segments that only hold older records are removed.
    void advance_to(Lsn lsn);

    Lsn last_lsn() const;     // last LSN written (0 if none)
    Lsn durable_lsn() const;  // last LSN known to be on disk
    std::vector<std::filesystem::path> segments() const;

private:
    Wal(std::filesystem::path dir, WalOptions opts);
    void rotate_locked();
    void sync_locked();
    void check_ok_locked() const;
    std::filesystem::path segment_path(Lsn first) const;

    std::filesystem::path dir_;
    WalOptions opts_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    AppendFile active_;
    std::uint64_t active_size_ = 0;
    std::vector<std::pair<Lsn, std::filesystem::path>> segs_;  // (first lsn, path), sorted
    Lsn next_lsn_ = 1;
    Lsn written_ = 0;
    Lsn durable_ = 0;
    bool failed_ = false;  // after a failed write the log is unusable until reopened
};

}  // namespace hve
