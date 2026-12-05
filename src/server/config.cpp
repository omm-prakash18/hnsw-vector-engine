#include "hve/server/config.hpp"

#include <cstdlib>
#include <fstream>
#include <stdexcept>

#include "hve/server/sha256.hpp"

namespace hve::server {

const char* to_string(Role r) {
    switch (r) {
        case Role::None: return "none";
        case Role::Read: return "read";
        case Role::Write: return "write";
        case Role::Admin: return "admin";
    }
    return "none";
}

bool parse_role(const std::string& s, Role& out) {
    if (s == "read") out = Role::Read;
    else if (s == "write") out = Role::Write;
    else if (s == "admin") out = Role::Admin;
    else return false;
    return true;
}

namespace {

SyncPolicy parse_sync(const std::string& s) {
    if (s == "always") return SyncPolicy::Always;
    if (s == "group_commit") return SyncPolicy::GroupCommit;
    if (s == "never") return SyncPolicy::Never;
    throw std::invalid_argument("wal_sync must be always, group_commit or never");
}

long long parse_int(const std::string& s, const char* what, long long lo, long long hi) {
    std::size_t used = 0;
    long long v = 0;
    try {
        v = std::stoll(s, &used);
    } catch (...) {
        used = 0;
    }
    if (used != s.size() || s.empty() || v < lo || v > hi) {
        throw std::invalid_argument(std::string(what) + " must be a whole number between " + std::to_string(lo) +
                                    " and " + std::to_string(hi));
    }
    return v;
}

double parse_double(const std::string& s, const char* what) {
    std::size_t used = 0;
    double v = -1;
    try {
        v = std::stod(s, &used);
    } catch (...) {
        used = 0;
    }
    if (used != s.size() || s.empty() || !(v >= 0)) throw std::invalid_argument(std::string(what) + " must be a number >= 0");
    return v;
}

template <class T>
T get_num(const Json& j, const char* key, T def, double lo, double hi) {
    if (!j.contains(key)) return def;
    if (!j[key].is_number()) throw std::invalid_argument(std::string("config: \"") + key + "\" must be a number");
    const double v = j[key].get<double>();
    if (v < lo || v > hi) {
        throw std::invalid_argument(std::string("config: \"") + key + "\" must be between " + std::to_string(lo) +
                                    " and " + std::to_string(hi));
    }
    return static_cast<T>(v);
}

}  // namespace

void parse_bind(const std::string& s, std::string& host, int& port) {
    const auto colon = s.rfind(':');
    if (colon == std::string::npos || colon == 0) throw std::invalid_argument("bind must look like host:port");
    host = s.substr(0, colon);
    port = static_cast<int>(parse_int(s.substr(colon + 1), "bind port", 0, 65535));
}

ServerConfig server_config_from_json(const Json& j) {
    if (!j.is_object()) throw std::invalid_argument("config file must be a JSON object");
    ServerConfig c;
    if (j.contains("bind")) {
        if (!j["bind"].is_string()) throw std::invalid_argument("config: \"bind\" must be a string");
        parse_bind(j["bind"].get<std::string>(), c.host, c.port);
    }
    if (j.contains("data_dir")) {
        if (!j["data_dir"].is_string()) throw std::invalid_argument("config: \"data_dir\" must be a string");
        c.data_dir = j["data_dir"].get<std::string>();
    }
    c.threads = get_num<std::size_t>(j, "threads", c.threads, 1, 1024);
    c.request_timeout_ms = get_num<int>(j, "request_timeout_ms", c.request_timeout_ms, 1, 3600000);
    c.max_body_bytes = get_num<std::size_t>(j, "max_body_bytes", c.max_body_bytes, 1024, 1ull << 31);
    if (j.contains("wal_sync")) {
        if (!j["wal_sync"].is_string()) throw std::invalid_argument("config: \"wal_sync\" must be a string");
        c.wal_sync = parse_sync(j["wal_sync"].get<std::string>());
    }
    c.group_commit_us = get_num<int>(j, "group_commit_us", c.group_commit_us, 0, 1000000);
    c.snapshot_every_ops = get_num<std::size_t>(j, "snapshot_every_ops", c.snapshot_every_ops, 0, 1e12);
    c.read_rps = get_num<double>(j, "read_rps", c.read_rps, 0, 1e9);
    c.write_rps = get_num<double>(j, "write_rps", c.write_rps, 0, 1e9);
    c.max_inflight_heavy = get_num<std::size_t>(j, "max_inflight_heavy", c.max_inflight_heavy, 1, 100000);
    if (j.contains("log_requests")) {
        if (!j["log_requests"].is_boolean()) throw std::invalid_argument("config: \"log_requests\" must be true or false");
        c.log_requests = j["log_requests"].get<bool>();
    }
    if (j.contains("cors_origins")) {
        for (const auto& o : j["cors_origins"]) {
            if (!o.is_string()) throw std::invalid_argument("config: \"cors_origins\" must be strings");
            c.cors_origins.push_back(o.get<std::string>());
        }
    }
    if (j.contains("api_keys")) {
        if (!j["api_keys"].is_array()) throw std::invalid_argument("config: \"api_keys\" must be an array");
        for (const auto& k : j["api_keys"]) {
            ApiKey key;
            if (!k.is_object() || !k.contains("sha256") || !k["sha256"].is_string() || !k.contains("role") ||
                !k["role"].is_string()) {
                throw std::invalid_argument("config: each api key needs \"sha256\" and \"role\"");
            }
            key.sha256_hex = k["sha256"].get<std::string>();
            if (key.sha256_hex.size() != 64) throw std::invalid_argument("config: api key sha256 must be 64 hex characters");
            for (char& ch : key.sha256_hex) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (!parse_role(k["role"].get<std::string>(), key.role)) {
                throw std::invalid_argument("config: api key role must be read, write or admin");
            }
            key.name = k.value("name", "key-" + key.sha256_hex.substr(0, 8));
            c.api_keys.push_back(key);
        }
    }
    return c;
}

ServerConfig load_config(const std::optional<std::filesystem::path>& file, const EnvLookup& env) {
    ServerConfig c;
    if (file) {
        std::ifstream in(*file);
        if (!in) throw std::invalid_argument("cannot read config file " + file->string());
        const Json j = Json::parse(in, nullptr, false);
        if (j.is_discarded()) throw std::invalid_argument("config file " + file->string() + " is not valid JSON");
        c = server_config_from_json(j);
    }
    if (auto v = env("HVE_BIND")) parse_bind(*v, c.host, c.port);
    if (auto v = env("HVE_DATA_DIR")) c.data_dir = *v;
    if (auto v = env("HVE_THREADS")) c.threads = static_cast<std::size_t>(parse_int(*v, "HVE_THREADS", 1, 1024));
    if (auto v = env("HVE_READ_RPS")) c.read_rps = parse_double(*v, "HVE_READ_RPS");
    if (auto v = env("HVE_WRITE_RPS")) c.write_rps = parse_double(*v, "HVE_WRITE_RPS");
    if (auto v = env("HVE_WAL_SYNC")) c.wal_sync = parse_sync(*v);
    if (auto v = env("HVE_SNAPSHOT_EVERY_OPS")) {
        c.snapshot_every_ops = static_cast<std::size_t>(parse_int(*v, "HVE_SNAPSHOT_EVERY_OPS", 0, 1000000000000LL));
    }
    if (auto v = env("HVE_LOG_REQUESTS")) c.log_requests = *v != "0" && *v != "false";
    if (auto v = env("HVE_API_KEY")) {
        if (v->size() < 16) throw std::invalid_argument("HVE_API_KEY must be at least 16 characters");
        c.api_keys.push_back({"env", sha256_hex(*v), Role::Admin});
    }
    return c;
}

ServerConfig load_config(const std::optional<std::filesystem::path>& file) {
    return load_config(file, [](const std::string& name) -> std::optional<std::string> {
#if defined(_MSC_VER)
        char* buf = nullptr;
        std::size_t len = 0;
        if (_dupenv_s(&buf, &len, name.c_str()) != 0 || !buf) return std::nullopt;
        std::string v(buf);
        std::free(buf);
        return v;
#else
        const char* v = std::getenv(name.c_str());
        return v ? std::optional<std::string>(v) : std::nullopt;
#endif
    });
}

CollectionOptions ServerConfig::collection_options() const {
    CollectionOptions o;
    o.wal.sync = wal_sync;
    o.wal.group_commit_window = std::chrono::microseconds(group_commit_us);
    o.snapshot_every_ops = snapshot_every_ops;
    return o;
}

}  // namespace hve::server
