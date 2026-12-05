#pragma once

#include <algorithm>
#include <cctype>
#include <map>
#include <stdexcept>
#include <string>

#include "hve/filter/filter.hpp"  // Json

namespace hve::server {

struct CaseInsensitiveLess {
    bool operator()(const std::string& a, const std::string& b) const {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(), [](char x, char y) {
            return std::tolower(static_cast<unsigned char>(x)) < std::tolower(static_cast<unsigned char>(y));
        });
    }
};
using Headers = std::map<std::string, std::string, CaseInsensitiveLess>;

// Transport-independent request/response. The app and every middleware work on these, so
// they can be tested without sockets; http_server.cpp converts to and from cpp-httplib.
struct HttpRequest {
    std::string method;
    std::string path;
    Headers headers;
    std::map<std::string, std::string> query;
    std::string body;
    std::string remote_addr;

    std::string header(const std::string& name) const {
        auto it = headers.find(name);
        return it == headers.end() ? std::string() : it->second;
    }
};

struct HttpResponse {
    int status = 200;
    Headers headers;
    std::string body;

    void json(int code, const Json& j) {
        status = code;
        headers["Content-Type"] = "application/json";
        body = j.dump();
    }
    void text(int code, std::string s, std::string type = "text/plain; charset=utf-8") {
        status = code;
        headers["Content-Type"] = std::move(type);
        body = std::move(s);
    }
};

// An error with an HTTP status and a stable machine-readable code.
struct HttpError : std::runtime_error {
    int status;
    std::string code;
    Headers headers;  // e.g. Retry-After
    HttpError(int s, std::string c, const std::string& msg) : std::runtime_error(msg), status(s), code(std::move(c)) {}
};

enum class Role { None = 0, Read = 1, Write = 2, Admin = 3 };
const char* to_string(Role r);
bool parse_role(const std::string& s, Role& out);

}  // namespace hve::server
