#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "hve/storage/wal.hpp"

namespace hve {

// One file inside a snapshot and the function that writes its contents.
struct SnapshotPart {
    std::string name;
    std::function<void(std::ostream&)> write;
};

struct SnapshotInfo {
    Lsn lsn = 0;
    std::filesystem::path dir;
};

// Snapshot folders live next to the WAL:
//   <root>/snapshot-00000000000000000042/{graph.bin, ..., MANIFEST}
//
// Writing: every part goes into snapshot-tmp-<lsn>/, each file is synced, a MANIFEST with
// size + CRC-32C per file is written last, then the folder is renamed into place in one step.
// A crash at any point leaves either the old state or the complete new snapshot.
//
// MANIFEST (text):
//   hve-snapshot 1
//   lsn 42
//   file graph.bin 123456 3735928559
//   end
SnapshotInfo write_snapshot(const std::filesystem::path& root, Lsn lsn,
                            const std::vector<SnapshotPart>& parts);

// All snapshot folders, newest first (not checked).
std::vector<SnapshotInfo> list_snapshots(const std::filesystem::path& root);

// Checks the MANIFEST and every file's size and checksum.
bool verify_snapshot(const SnapshotInfo& snap, std::string* why = nullptr);

// Newest snapshot that passes verify_snapshot(). Damaged ones are skipped and described
// in `skipped`.
std::optional<SnapshotInfo> latest_valid_snapshot(const std::filesystem::path& root,
                                                  std::vector<std::string>* skipped = nullptr);

// Keeps the newest `keep` snapshots and deletes the rest. Returns how many were deleted.
std::size_t prune_snapshots(const std::filesystem::path& root, std::size_t keep);

// Removes half-written snapshot-tmp-* folders left by a crash.
void remove_temp_snapshots(const std::filesystem::path& root);

}  // namespace hve
