#include "hve/storage/file.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>

#include "hve/storage/errors.hpp"

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hve {

namespace fs = std::filesystem;

namespace {
[[noreturn]] void fail(const std::string& what, const fs::path& p) {
    throw IoError(what + " failed for " + p.string() + ": " + std::strerror(errno));
}
}  // namespace

AppendFile AppendFile::open(const fs::path& path) {
    AppendFile f;
    f.path_ = path;
#if defined(_WIN32)
    f.fd_ = _wopen(path.c_str(), _O_WRONLY | _O_CREAT | _O_APPEND | _O_BINARY | _O_NOINHERIT,
                   _S_IREAD | _S_IWRITE);
#else
    f.fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
#endif
    if (f.fd_ < 0) fail("open", path);
    return f;
}

AppendFile::AppendFile(AppendFile&& o) noexcept
    : fd_(std::exchange(o.fd_, -1)), path_(std::move(o.path_)) {}

AppendFile& AppendFile::operator=(AppendFile&& o) noexcept {
    if (this != &o) {
        close();
        fd_ = std::exchange(o.fd_, -1);
        path_ = std::move(o.path_);
    }
    return *this;
}

AppendFile::~AppendFile() { close(); }

void AppendFile::write_all(const void* data, std::size_t n) {
    const char* p = static_cast<const char*>(data);
    while (n > 0) {
        const std::size_t chunk = std::min<std::size_t>(n, 1u << 30);
#if defined(_WIN32)
        const int w = _write(fd_, p, static_cast<unsigned>(chunk));
#else
        const ssize_t w = ::write(fd_, p, chunk);
        if (w < 0 && errno == EINTR) continue;
#endif
        if (w <= 0) fail("write", path_);
        p += w;
        n -= static_cast<std::size_t>(w);
    }
}

void AppendFile::sync() {
#if defined(_WIN32)
    if (_commit(fd_) != 0) fail("commit", path_);
#else
    if (::fsync(fd_) != 0) fail("fsync", path_);
#endif
}

void AppendFile::close() {
    if (fd_ < 0) return;
#if defined(_WIN32)
    _close(fd_);
#else
    ::close(fd_);
#endif
    fd_ = -1;
}

std::uint64_t AppendFile::size() const {
#if defined(_WIN32)
    const __int64 s = _filelengthi64(fd_);
    if (s < 0) fail("stat", path_);
    return static_cast<std::uint64_t>(s);
#else
    struct stat st {};
    if (::fstat(fd_, &st) != 0) fail("stat", path_);
    return static_cast<std::uint64_t>(st.st_size);
#endif
}

void sync_path(const fs::path& file) {
#if defined(_WIN32)
    const int fd = _wopen(file.c_str(), _O_RDWR | _O_BINARY | _O_NOINHERIT);
    if (fd < 0) fail("open", file);
    const int r = _commit(fd);
    _close(fd);
    if (r != 0) fail("commit", file);
#else
    const int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("open", file);
    const int r = ::fsync(fd);
    ::close(fd);
    if (r != 0) fail("fsync", file);
#endif
}

void sync_dir([[maybe_unused]] const fs::path& dir) {
#if !defined(_WIN32)
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) fail("open dir", dir);
    const int r = ::fsync(fd);
    ::close(fd);
    if (r != 0) fail("fsync dir", dir);
#endif
}

void write_file_atomic(const fs::path& path, const std::string& data) {
    fs::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
        out.flush();
        if (!out) throw IoError("write failed: " + tmp.string());
    }
    sync_path(tmp);
    fs::rename(tmp, path);
    sync_dir(path.parent_path());
}

}  // namespace hve
