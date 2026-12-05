#pragma once

#include <stdexcept>
#include <string>

#include "hve/filter/filter.hpp"  // FilterError is a bad request too

namespace hve {

// Errors the engine raises for bad input or missing things. The HTTP layer maps them:
//   BadRequest / FilterError / std::invalid_argument -> 400
//   NotFound -> 404, Conflict -> 409, Timeout -> 408
struct BadRequest : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
struct NotFound : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Conflict : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Timeout : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace hve
