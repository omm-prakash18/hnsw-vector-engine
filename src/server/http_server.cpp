#include "hve/server/http_server.hpp"

#include <httplib.h>

namespace hve::server {

struct HttpServer::Impl {
    App& app;
    httplib::Server svr;
    explicit Impl(App& a) : app(a) {}
};

HttpServer::HttpServer(App& app, std::size_t threads) : impl_(std::make_unique<Impl>(app)) {
    auto& svr = impl_->svr;
    svr.new_task_queue = [threads] { return new httplib::ThreadPool(threads); };
    // BodyLimit gives the JSON error; this is only a backstop a little above it.
    svr.set_payload_max_length(app.config().max_body_bytes + 1024);
    svr.set_read_timeout(30, 0);
    svr.set_write_timeout(30, 0);
    svr.set_keep_alive_max_count(1000);
    // Without this, small responses on keep-alive connections wait ~40 ms for a delayed ACK
    // (Nagle). The first SciFact run showed exactly that: p50 42 ms for every request.
    svr.set_tcp_nodelay(true);

    auto handler = [this](const httplib::Request& in, httplib::Response& out) {
        HttpRequest req;
        req.method = in.method;
        req.path = in.path;
        req.body = in.body;
        req.remote_addr = in.remote_addr;
        for (const auto& [k, v] : in.headers) req.headers[k] = v;
        for (const auto& [k, v] : in.params) req.query.emplace(k, v);

        HttpResponse res = impl_->app.handle(std::move(req));
        out.status = res.status;
        std::string type = "application/json";
        for (const auto& [k, v] : res.headers) {
            if (!CaseInsensitiveLess{}(k, "Content-Type") && !CaseInsensitiveLess{}("Content-Type", k)) {
                type = v;
            } else {
                out.set_header(k, v);
            }
        }
        if (!res.body.empty()) out.set_content(res.body, type);
    };
    const std::string any = R"(/.*)";
    svr.Get(any, handler);
    svr.Post(any, handler);
    svr.Put(any, handler);
    svr.Patch(any, handler);
    svr.Delete(any, handler);
    svr.Options(any, handler);
}

HttpServer::~HttpServer() = default;

int HttpServer::bind(const std::string& host, int port) {
    if (port == 0) return impl_->svr.bind_to_any_port(host);
    return impl_->svr.bind_to_port(host, port) ? port : -1;
}

bool HttpServer::run() { return impl_->svr.listen_after_bind(); }

void HttpServer::stop() { impl_->svr.stop(); }

}  // namespace hve::server
