#pragma once

#include <memory>
#include <string>

#include "hve/server/app.hpp"

namespace hve::server {

// Serves an App over HTTP/1.1 with cpp-httplib (thread pool, keep-alive). The App does all
// the work; this class only converts requests and responses.
class HttpServer {
public:
    HttpServer(App& app, std::size_t threads);
    ~HttpServer();

    // Binds the socket. Port 0 picks a free port. Returns the bound port, or -1 on failure.
    int bind(const std::string& host, int port);
    // Serves until stop() is called. Call bind() first.
    bool run();
    // Stops accepting and returns from run() once in-flight requests finish. Thread-safe.
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hve::server
