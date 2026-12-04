#pragma once

#include <stdexcept>
#include <string>

namespace hve {

// A read or write to disk failed (disk full, permissions, ...).
struct IoError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Data on disk is damaged in a way recovery cannot safely skip.
struct CorruptionError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace hve
