#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <shared_mutex>
#include <string>
#include <vector>

#include "hve/engine/collection.hpp"

namespace hve {

// All collections under <data_dir>/collections/<name>/. Opens every one at startup
// (snapshot + WAL replay); a collection that fails to open stops the server instead of
// silently disappearing.
class CollectionManager {
public:
    CollectionManager(std::filesystem::path data_dir, CollectionOptions opts = {});
    ~CollectionManager();

    // Throws BadRequest for a bad name or config, Conflict if it exists.
    std::shared_ptr<Collection> create(const CollectionConfig& cfg);
    // nullptr if there is no such collection.
    std::shared_ptr<Collection> get(const std::string& name) const;
    // Throws NotFound. In-flight requests that still hold the collection finish first.
    void drop(const std::string& name);
    std::vector<std::string> list() const;

    // Letters, digits, '_' and '-', 1 to 64 characters.
    static bool valid_name(const std::string& name);

private:
    std::filesystem::path root_;
    CollectionOptions opts_;
    mutable std::shared_mutex mu_;
    std::map<std::string, std::shared_ptr<Collection>> cols_;
};

}  // namespace hve
