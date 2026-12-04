#include "hve/storage/wal.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>

#include "hve/storage/crc32c.hpp"
#include "hve/storage/errors.hpp"
#include "hve/util/bytes.hpp"

namespace hve {

namespace fs = std::filesystem;

namespace {

std::string lsn_name(Lsn lsn) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%020llu", static_cast<unsigned long long>(lsn));
    return buf;
}

bool parse_segment_name(const fs::path& p, Lsn& out) {
    const std::string name = p.filename().string();
    if (name.size() != 24 || name.substr(20) != ".log") return false;
    Lsn v = 0;
    for (int i = 0; i < 20; ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
        v = v * 10 + static_cast<Lsn>(name[i] - '0');
    }
    out = v;
    return true;
}

std::string read_all(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw IoError("cannot open " + p.string());
    return std::string(std::istreambuf_iterator<char>(in), {});
}

std::string encode(Lsn lsn, RecordType type, std::string_view payload) {
    std::string body;
    body.reserve(9 + payload.size());
    bytes::put_u64(body, lsn);
    bytes::put_u8(body, static_cast<std::uint8_t>(type));
    body.append(payload);

    std::string rec;
    rec.reserve(8 + body.size());
    bytes::put_u32(rec, static_cast<std::uint32_t>(payload.size()));
    bytes::put_u32(rec, crc32c(body.data(), body.size()));
    rec += body;
    return rec;
}

}  // namespace

Wal::Wal(fs::path dir, WalOptions opts) : dir_(std::move(dir)), opts_(opts) {}

Wal::~Wal() {
    std::lock_guard g(mu_);
    if (!failed_ && active_.is_open()) {
        try {
            active_.sync();
        } catch (...) {
            // Destructors must not throw; the records are in the OS anyway.
        }
    }
}

fs::path Wal::segment_path(Lsn first) const { return dir_ / (lsn_name(first) + ".log"); }

WalOpenResult Wal::open(const fs::path& dir, WalOptions opts) {
    fs::create_directories(dir);
    std::unique_ptr<Wal> wal(new Wal(dir, opts));
    WalOpenResult res;

    for (const auto& e : fs::directory_iterator(dir)) {
        Lsn first;
        if (e.is_regular_file() && parse_segment_name(e.path(), first)) {
            wal->segs_.emplace_back(first, e.path());
        }
    }
    std::sort(wal->segs_.begin(), wal->segs_.end());

    Lsn expected = 0;  // 0 = not known yet
    for (std::size_t s = 0; s < wal->segs_.size(); ++s) {
        const bool last_seg = s + 1 == wal->segs_.size();
        const auto& [seg_first, path] = wal->segs_[s];
        const std::string data = read_all(path);
        std::size_t pos = 0;
        bool torn = false;

        while (pos < data.size()) {
            if (data.size() - pos < kHeaderSize) {
                torn = true;
                break;
            }
            const std::uint32_t len = bytes::get_u32(data.data() + pos);
            const std::uint32_t crc = bytes::get_u32(data.data() + pos + 4);
            if (data.size() - pos - kHeaderSize < len) {
                torn = true;
                break;
            }
            const char* body = data.data() + pos + 8;
            const std::size_t body_len = 9 + static_cast<std::size_t>(len);
            if (crc32c(body, body_len) != crc) {
                torn = true;
                break;
            }
            Record r;
            r.lsn = bytes::get_u64(body);
            r.type = static_cast<RecordType>(static_cast<std::uint8_t>(body[8]));
            r.payload.assign(body + 9, len);

            if (expected == 0 && pos == 0 && r.lsn != seg_first) {
                throw CorruptionError("segment " + path.string() + " starts at the wrong lsn");
            }
            if (expected != 0 && r.lsn != expected) {
                throw CorruptionError("lsn gap in " + path.string() + ": expected " +
                                      std::to_string(expected) + ", found " + std::to_string(r.lsn));
            }
            expected = r.lsn + 1;
            res.records.push_back(std::move(r));
            pos += kHeaderSize + len;
        }

        if (torn) {
            if (!last_seg) {
                throw CorruptionError("damaged record in " + path.string() + " at byte " +
                                      std::to_string(pos) + " (not the last segment)");
            }
            res.truncated_bytes = data.size() - pos;
            fs::resize_file(path, pos);
            sync_path(path);
        }
    }

    Lsn next = 1;
    if (!res.records.empty()) next = res.records.back().lsn + 1;
    if (!wal->segs_.empty()) next = std::max(next, wal->segs_.back().first);
    wal->next_lsn_ = next;
    wal->written_ = wal->durable_ = next - 1;

    if (wal->segs_.empty()) {
        wal->segs_.emplace_back(next, wal->segment_path(next));
    }
    wal->active_ = AppendFile::open(wal->segs_.back().second);
    wal->active_size_ = wal->active_.size();
    sync_dir(dir);

    res.wal = std::move(wal);
    return res;
}

void Wal::check_ok_locked() const {
    if (failed_) throw IoError("WAL is in a failed state after an earlier write error; reopen it");
}

Lsn Wal::write(RecordType type, std::string_view payload) {
    if (payload.size() > 0xFFFFFFFFu) throw std::invalid_argument("WAL record too large");
    std::lock_guard g(mu_);
    check_ok_locked();
    if (active_size_ >= opts_.segment_bytes) rotate_locked();

    const Lsn lsn = next_lsn_;
    const std::string rec = encode(lsn, type, payload);
    try {
        active_.write_all(rec.data(), rec.size());
        if (opts_.sync == SyncPolicy::Always) active_.sync();
    } catch (...) {
        failed_ = true;  // a half-written record may be on disk; recovery will cut it off
        throw;
    }
    ++next_lsn_;
    active_size_ += rec.size();
    written_ = lsn;
    if (opts_.sync != SyncPolicy::GroupCommit) {
        durable_ = lsn;  // Always: synced above. Never: as durable as it will get.
        cv_.notify_all();
    }
    return lsn;
}

void Wal::wait_durable(Lsn lsn) {
    std::unique_lock lk(mu_);
    if (durable_ >= lsn) return;
    check_ok_locked();
    // Give other writers a moment to join the same fsync.
    cv_.wait_for(lk, opts_.group_commit_window, [&] { return durable_ >= lsn || failed_; });
    if (durable_ >= lsn) return;
    sync_locked();
}

Lsn Wal::append(RecordType type, std::string_view payload) {
    const Lsn lsn = write(type, payload);
    wait_durable(lsn);
    return lsn;
}

void Wal::sync_locked() {
    check_ok_locked();
    if (durable_ >= written_) return;
    try {
        active_.sync();
    } catch (...) {
        failed_ = true;
        cv_.notify_all();
        throw;
    }
    durable_ = written_;
    cv_.notify_all();
}

void Wal::sync() {
    std::lock_guard g(mu_);
    sync_locked();
}

void Wal::rotate_locked() {
    if (active_size_ == 0) return;
    sync_locked();  // older segments are always fully durable
    active_.close();
    const fs::path p = segment_path(next_lsn_);
    active_ = AppendFile::open(p);
    active_size_ = 0;
    segs_.emplace_back(next_lsn_, p);
    sync_dir(dir_);
}

void Wal::rotate() {
    std::lock_guard g(mu_);
    check_ok_locked();
    rotate_locked();
}

std::size_t Wal::truncate_through(Lsn lsn) {
    std::lock_guard g(mu_);
    std::size_t removed = 0;
    // Segment i holds LSNs [first_i, first_{i+1} - 1]; drop it if all of them are <= lsn.
    while (segs_.size() > 1 && segs_[1].first <= lsn + 1) {
        fs::remove(segs_.front().second);
        segs_.erase(segs_.begin());
        ++removed;
    }
    if (removed) sync_dir(dir_);
    return removed;
}

void Wal::advance_to(Lsn lsn) {
    std::lock_guard g(mu_);
    check_ok_locked();
    if (next_lsn_ > lsn) return;
    // Everything in the log is older than `lsn`, so it is covered by the snapshot.
    active_.close();
    for (const auto& s : segs_) fs::remove(s.second);
    segs_.clear();
    next_lsn_ = lsn + 1;
    written_ = durable_ = lsn;
    const fs::path p = segment_path(next_lsn_);
    active_ = AppendFile::open(p);
    active_size_ = 0;
    segs_.emplace_back(next_lsn_, p);
    sync_dir(dir_);
}

Lsn Wal::last_lsn() const {
    std::lock_guard g(mu_);
    return written_;
}

Lsn Wal::durable_lsn() const {
    std::lock_guard g(mu_);
    return durable_;
}

std::vector<fs::path> Wal::segments() const {
    std::lock_guard g(mu_);
    std::vector<fs::path> out;
    for (const auto& s : segs_) out.push_back(s.second);
    return out;
}

}  // namespace hve
