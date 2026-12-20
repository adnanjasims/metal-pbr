#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mpbr {

/// Writes tightly packed 8-bit RGBA pixels (top-down row order) to a lossless PNG file.
bool writeRgbaPng(const std::string& path, std::uint32_t width, std::uint32_t height,
                  const std::vector<std::uint8_t>& rgba);

/// Computes Peak Signal-to-Noise Ratio (dB) across RGB channels between two equal-sized RGBA buffers.
[[nodiscard]] double computeRgbaPsnr(const std::vector<std::uint8_t>& a,
                                     const std::vector<std::uint8_t>& b);

}  // namespace mpbr
