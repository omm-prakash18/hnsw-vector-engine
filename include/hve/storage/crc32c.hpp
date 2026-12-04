#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace hve {

// CRC-32C (Castagnoli). Chainable: crc32c(b, nb, crc32c(a, na)) == crc32c(a + b).
std::uint32_t crc32c(const void* data, std::size_t n, std::uint32_t crc = 0);

// CRC-32C of a whole file, read in chunks. Throws IoError if it cannot be read.
std::uint32_t crc32c_file(const std::filesystem::path& path);

}  // namespace hve
