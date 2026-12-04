#include "hve/storage/snapshot.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "hve/storage/crc32c.hpp"
#include "hve/storage/errors.hpp"
#include "hve/storage/file.hpp"

namespace hve {

namespace fs = std::filesystem;

namespace {

constexpr const char* kPrefix = "snapshot-";
constexpr const char* kTmpPrefix = "snapshot-tmp-";

std::string pad20(Lsn lsn) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%020llu", static_cast<unsigned long long>(lsn));
    return buf;
}

bool parse_snapshot_name(const std::string& name, Lsn& out) {
    const std::string pre = kPrefix;
    if (name.size() != pre.size() + 20 || name.compare(0, pre.size(), pre) != 0) return false;
    Lsn v = 0;
    for (std::size_t i = pre.size(); i < name.size(); ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
        v = v * 10 + static_cast<Lsn>(name[i] - '0');
    }
    out = v;
    return true;
}

bool fail_with(std::string* why, const std::string& msg) {
    if (why) *why = msg;
    return false;
}

}  // namespace

SnapshotInfo write_snapshot(const fs::path& root, Lsn lsn, const std::vector<SnapshotPart>& parts) {
    fs::create_directories(root);
    const fs::path final_dir = root / (kPrefix + pad20(lsn));
    if (fs::exists(final_dir)) return {lsn, final_dir};  // nothing changed since that snapshot

    const fs::path tmp = root / (kTmpPrefix + pad20(lsn));
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    std::ostringstream manifest;
    manifest << "hve-snapshot 1\n" << "lsn " << lsn << "\n";
    for (const auto& part : parts) {
        if (part.name.empty() || part.name == "MANIFEST" ||
            part.name.find_first_of("/\\ \n") != std::string::npos) {
            throw std::invalid_argument("bad snapshot part name: " + part.name);
        }
        const fs::path p = tmp / part.name;
        {
            std::ofstream out(p, std::ios::binary | std::ios::trunc);
            if (!out) throw IoError("cannot create " + p.string());
            part.write(out);
            out.flush();
            if (!out) throw IoError("write failed: " + p.string());
        }
        sync_path(p);
        manifest << "file " << part.name << ' ' << fs::file_size(p) << ' ' << crc32c_file(p) << "\n";
    }
    manifest << "end\n";

    const fs::path mp = tmp / "MANIFEST";
    {
        std::ofstream out(mp, std::ios::binary | std::ios::trunc);
        const std::string s = manifest.str();
        out.write(s.data(), static_cast<std::streamsize>(s.size()));
        out.flush();
        if (!out) throw IoError("write failed: " + mp.string());
    }
    sync_path(mp);
    sync_dir(tmp);

    fs::rename(tmp, final_dir);  // the commit point
    sync_dir(root);
    return {lsn, final_dir};
}

std::vector<SnapshotInfo> list_snapshots(const fs::path& root) {
    std::vector<SnapshotInfo> out;
    if (!fs::exists(root)) return out;
    for (const auto& e : fs::directory_iterator(root)) {
        Lsn lsn;
        if (e.is_directory() && parse_snapshot_name(e.path().filename().string(), lsn)) {
            out.push_back({lsn, e.path()});
        }
    }
    std::sort(out.begin(), out.end(),
              [](const SnapshotInfo& a, const SnapshotInfo& b) { return a.lsn > b.lsn; });
    return out;
}

bool verify_snapshot(const SnapshotInfo& snap, std::string* why) {
    std::ifstream in(snap.dir / "MANIFEST");
    if (!in) return fail_with(why, "missing MANIFEST");

    std::string line;
    if (!std::getline(in, line) || line != "hve-snapshot 1") return fail_with(why, "bad MANIFEST header");
    if (!std::getline(in, line) || line != "lsn " + std::to_string(snap.lsn)) {
        return fail_with(why, "MANIFEST lsn does not match folder name");
    }
    bool ended = false;
    while (std::getline(in, line)) {
        if (line == "end") {
            ended = true;
            break;
        }
        std::istringstream ls(line);
        std::string tag, name;
        std::uint64_t size = 0;
        std::uint32_t crc = 0;
        if (!(ls >> tag >> name >> size >> crc) || tag != "file") {
            return fail_with(why, "bad MANIFEST line: " + line);
        }
        const fs::path p = snap.dir / name;
        std::error_code ec;
        const auto actual = fs::file_size(p, ec);
        if (ec) return fail_with(why, name + " is missing");
        if (actual != size) return fail_with(why, name + " has the wrong size");
        if (crc32c_file(p) != crc) return fail_with(why, name + " has a bad checksum");
    }
    if (!ended) return fail_with(why, "MANIFEST is truncated");
    return true;
}

std::optional<SnapshotInfo> latest_valid_snapshot(const fs::path& root,
                                                  std::vector<std::string>* skipped) {
    for (const auto& s : list_snapshots(root)) {
        std::string why;
        if (verify_snapshot(s, &why)) return s;
        if (skipped) skipped->push_back(s.dir.filename().string() + ": " + why);
    }
    return std::nullopt;
}

std::size_t prune_snapshots(const fs::path& root, std::size_t keep) {
    const auto all = list_snapshots(root);
    std::size_t removed = 0;
    for (std::size_t i = keep; i < all.size(); ++i) {
        fs::remove_all(all[i].dir);
        ++removed;
    }
    if (removed) sync_dir(root);
    return removed;
}

void remove_temp_snapshots(const fs::path& root) {
    if (!fs::exists(root)) return;
    const std::string pre = kTmpPrefix;
    std::vector<fs::path> doomed;
    for (const auto& e : fs::directory_iterator(root)) {
        if (e.is_directory() && e.path().filename().string().rfind(pre, 0) == 0) doomed.push_back(e.path());
    }
    for (const auto& p : doomed) fs::remove_all(p);
}

}  // namespace hve
