#pragma once

#include <memory>
#include <string>
#include <vector>

#include "hve/engine/collection_manager.hpp"
#include "hve/server/config.hpp"
#include "hve/server/metrics.hpp"
#include "hve/server/middleware.hpp"

namespace hve::server {

// Path patterns like "/v1/collections/{name}/points/{id}".
class Router {
public:
    struct Route {
        std::string method;
        std::string pattern;
        Role role = Role::Read;
        bool heavy = false;
        bool write = false;
        Handler handler;
        std::vector<std::string> parts;
    };

    void add(std::string method, std::string pattern, Role role, bool heavy, bool write, Handler h);

    struct Match {
        const Route* route = nullptr;  // null: no route for this method
        std::vector<std::string> allowed;  // methods the path does accept (for 405)
    };
    Match match(const std::string& method, const std::string& path, std::map<std::string, std::string>& params) const;

private:
    std::vector<Route> routes_;
};

// The HTTP API from docs/API.md on top of a CollectionManager. Transport-free: http_server.cpp
// feeds it requests from sockets, tests call handle() directly.
//
// Middleware order (outermost first):
//   RequestId -> AccessLog -> Metrics -> Cors -> Recover -> BodyLimit -> Auth -> RateLimit
//   -> Timeout -> ConcurrencyLimit -> handler
class App {
public:
    App(ServerConfig cfg, std::shared_ptr<CollectionManager> mgr, LogSink log = {});

    HttpResponse handle(HttpRequest req);

    Metrics& metrics() { return metrics_; }
    const ServerConfig& config() const { return cfg_; }
    CollectionManager& collections() { return *mgr_; }

private:
    void routes();
    std::shared_ptr<Collection> collection(const Context& ctx) const;

    ServerConfig cfg_;
    std::shared_ptr<CollectionManager> mgr_;
    LogSink log_;
    Metrics metrics_;
    Pipeline pipeline_;
    Router router_;
};

}  // namespace hve::server
