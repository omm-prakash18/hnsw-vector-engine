#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace hve::server {

// SHA-256 (FIPS 180-4). Used to store API keys as hashes instead of plain text.
std::array<std::uint8_t, 32> sha256(std::string_view data);
std::string sha256_hex(std::string_view data);

// Compares two strings in time that depends only on their lengths, so a wrong key does
// not leak how many leading characters were right.
bool constant_time_equal(std::string_view a, std::string_view b);

}  // namespace hve::server
