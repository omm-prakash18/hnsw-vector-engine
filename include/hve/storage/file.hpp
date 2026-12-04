#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace hve {

// Append-only file on a raw OS handle. There is no user-space buffer: once write_all()
// returns, the bytes are in the OS and survive a process crash; sync() makes them survive
// a power loss too.
class AppendFile {
public:
    AppendFile() = default;
    static AppendFile open(const std::filesystem::path& path);  // creates if missing
    AppendFile(AppendFile&& other) noexcept;
    AppendFile& operator=(AppendFile&& other) noexcept;
    AppendFile(const AppendFile&) = delete;
    AppendFile& operator=(const AppendFile&) = delete;
    ~AppendFile();

    void write_all(const void* data, std::size_t n);
    void sync();  // fsync / _commit
    void close();
    bool is_open() const { return fd_ >= 0; }
    std::uint64_t size() const;

private:
    int fd_ = -1;
    std::filesystem::path path_;
};

// Flushes an existing file's contents to disk.
void sync_path(const std::filesystem::path& file);

// Makes creates, renames and deletes inside `dir` durable (POSIX). No-op on Windows,
// where NTFS journals directory changes and directories cannot be opened for flushing.
void sync_dir(const std::filesystem::path& dir);

// Writes `data` to a temp file, syncs it, then renames it over `path`.
void write_file_atomic(const std::filesystem::path& path, const std::string& data);

}  // namespace hve
