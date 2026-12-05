// hve_server: the HTTP API.
//
//   hve_server [--config path/to/config.json]
//
// Settings come from the JSON file and HVE_* environment variables (see config.hpp).
// SIGINT/SIGTERM stop accepting connections, let in-flight requests finish, snapshot every
// collection so the next start does not need to replay the WAL, then exit.

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <iostream>
#include <mutex>
#include <thread>

#include "hve/server/http_server.hpp"

namespace {
std::atomic<bool> g_stop{false};
extern "C" void on_signal(int) { g_stop.store(true); }

std::mutex g_log_mu;
void log_line(const std::string& line) {
    std::lock_guard g(g_log_mu);
    std::cout << line << '\n' << std::flush;
}
void log_info(const std::string& msg, hve::Json extra = hve::Json::object()) {
    extra["level"] = "info";
    extra["msg"] = msg;
    log_line(extra.dump());
}
}  // namespace

int main(int argc, char** argv) {
    using namespace hve;
    using namespace hve::server;

    std::optional<std::filesystem::path> config_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            config_path = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::cout << "usage: hve_server [--config config.json]\n";
            return 0;
        } else {
            std::cerr << "unknown argument: " << argv[i] << "\n";
            return 2;
        }
    }

    try {
        const ServerConfig cfg = load_config(config_path);
        if (cfg.api_keys.empty()) {
            log_line(R"({"level":"warn","msg":"no API keys configured: authentication is OFF"})");
        }
        auto mgr = std::make_shared<CollectionManager>(cfg.data_dir, cfg.collection_options());
        log_info("collections opened", {{"count", mgr->list().size()}, {"data_dir", cfg.data_dir}});

        App app(cfg, mgr, log_line);
        HttpServer server(app, cfg.threads);
        const int port = server.bind(cfg.host, cfg.port);
        if (port < 0) {
            log_line(Json{{"level", "error"}, {"msg", "cannot bind"}, {"host", cfg.host}, {"port", cfg.port}}.dump());
            return 1;
        }

        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        std::thread watcher([&] {
            while (!g_stop.load()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            log_info("shutting down");
            server.stop();
        });

        log_info("listening", {{"host", cfg.host}, {"port", port}});
        server.run();
        g_stop.store(true);
        watcher.join();

        for (const auto& name : mgr->list()) {
            if (auto c = mgr->get(name)) {
                try {
                    log_info("snapshot", {{"collection", name}, {"lsn", c->snapshot()}});
                } catch (const std::exception& e) {
                    log_line(Json{{"level", "error"}, {"msg", "snapshot failed"}, {"collection", name}, {"error", e.what()}}.dump());
                }
            }
        }
        log_info("stopped");
        return 0;
    } catch (const std::exception& e) {
        log_line(Json{{"level", "error"}, {"msg", "fatal"}, {"error", e.what()}}.dump());
        return 1;
    }
}
