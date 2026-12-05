#include "hve/engine/collection_manager.hpp"

#include <chrono>
#include <thread>

#include "hve/engine/errors.hpp"
#include "hve/storage/file.hpp"

namespace hve {

namespace fs = std::filesystem;

bool CollectionManager::valid_name(const std::string& name) {
    if (name.empty() || name.size() > 64) return false;
    for (char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

CollectionManager::CollectionManager(fs::path data_dir, CollectionOptions opts)
    : root_(std::move(data_dir) / "collections"), opts_(opts) {
    fs::create_directories(root_);
    std::vector<fs::path> dirs;
    for (const auto& e : fs::directory_iterator(root_)) {
        if (e.is_directory()) dirs.push_back(e.path());
    }
    for (const auto& dir : dirs) {
        const std::string name = dir.filename().string();
        if (name.rfind(".dropped-", 0) == 0) {  // a drop that crashed before it finished
            std::error_code ec;
            fs::remove_all(dir, ec);
            continue;
        }
        if (!valid_name(name) || !fs::exists(dir / "collection.json")) continue;
        cols_[name] = Collection::open(dir, opts_);
    }
}

CollectionManager::~CollectionManager() = default;

std::shared_ptr<Collection> CollectionManager::create(const CollectionConfig& cfg) {
    if (!valid_name(cfg.name)) {
        throw BadRequest("collection name must be 1-64 letters, digits, '_' or '-'");
    }
    std::unique_lock g(mu_);
    if (cols_.count(cfg.name)) throw Conflict("collection \"" + cfg.name + "\" already exists");
    std::shared_ptr<Collection> c = Collection::create(root_ / cfg.name, cfg, opts_);
    cols_[cfg.name] = c;
    return c;
}

std::shared_ptr<Collection> CollectionManager::get(const std::string& name) const {
    std::shared_lock g(mu_);
    auto it = cols_.find(name);
    return it == cols_.end() ? nullptr : it->second;
}

void CollectionManager::drop(const std::string& name) {
    std::shared_ptr<Collection> c;
    {
        std::unique_lock g(mu_);
        auto it = cols_.find(name);
        if (it == cols_.end()) throw NotFound("collection \"" + name + "\" does not exist");
        c = std::move(it->second);
        cols_.erase(it);
    }
    // New requests can no longer find it. Wait (briefly) for in-flight ones to let go, so the
    // files are closed before they are deleted (Windows refuses to delete open files).
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (c.use_count() > 1 && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    c.reset();
    // Rename first so a crash halfway through the delete never leaves a half-collection
    // that would be opened on the next start.
    const fs::path dir = root_ / name;
    const fs::path doomed = root_ / (".dropped-" + name + "-" +
                                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::rename(dir, doomed, ec);
    sync_dir(root_);
    fs::remove_all(ec ? dir : doomed, ec);
}

std::vector<std::string> CollectionManager::list() const {
    std::shared_lock g(mu_);
    std::vector<std::string> out;
    for (const auto& [name, _] : cols_) out.push_back(name);
    return out;
}

}  // namespace hve
