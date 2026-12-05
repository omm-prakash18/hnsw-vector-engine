#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "hve/engine/types.hpp"
#include "hve/server/http.hpp"

namespace hve::server {

struct ApiKey {
    std::string name;        // shows up in logs, never the key itself
    std::string sha256_hex;  // SHA-256 of the key; the plain key is never stored
    Role role = Role::Read;
};

struct ServerConfig {
    std::string host = "0.0.0.0";
    int port = 8080;
    std::size_t threads = 8;
    std::string data_dir = "./data";

    int request_timeout_ms = 10000;
    std::size_t max_body_bytes = 32u << 20;

    SyncPolicy wal_sync = SyncPolicy::GroupCommit;
    int group_commit_us = 1000;
    std::size_t snapshot_every_ops = 100000;

    double read_rps = 0;   // per API key; 0 = unlimited
    double write_rps = 0;
    std::size_t max_inflight_heavy = 64;  // concurrent search/upsert requests

    std::vector<std::string> cors_origins;  // empty = CORS off
    std::vector<ApiKey> api_keys;           // empty = auth off (development only)
    bool log_requests = true;

    CollectionOptions collection_options() const;
};

// Reads a JSON config file (optional), then applies environment variables:
//   HVE_BIND=host:port  HVE_DATA_DIR  HVE_THREADS  HVE_API_KEY (plain key, admin role)
//   HVE_READ_RPS  HVE_WRITE_RPS  HVE_WAL_SYNC=always|group_commit|never
//   HVE_SNAPSHOT_EVERY_OPS  HVE_LOG_REQUESTS=0|1
// Throws std::invalid_argument naming the bad setting.
using EnvLookup = std::function<std::optional<std::string>(const std::string&)>;
ServerConfig load_config(const std::optional<std::filesystem::path>& file, const EnvLookup& env);
ServerConfig load_config(const std::optional<std::filesystem::path>& file);  // real environment
ServerConfig server_config_from_json(const Json& j);
void parse_bind(const std::string& s, std::string& host, int& port);

}  // namespace hve::server
