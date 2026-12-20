#include "mpbr/png_writer.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <zlib.h>

namespace mpbr {

namespace {

void appendBe32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
}

void writeChunk(std::vector<std::uint8_t>& out, const char type[4],
                const std::uint8_t* data, std::uint32_t len) {
  appendBe32(out, len);
  const std::size_t type_offset = out.size();
  out.insert(out.end(), type, type + 4);
  if (len > 0 && data != nullptr) {
    out.insert(out.end(), data, data + len);
  }
  const uLong crc = crc32(
      0L,
      out.data() + type_offset,
      static_cast<uInt>(len + 4)
  );
  appendBe32(out, static_cast<std::uint32_t>(crc));
}

}  // namespace

bool writeRgbaPng(const std::string& path, std::uint32_t width, std::uint32_t height,
                  const std::vector<std::uint8_t>& rgba) {
  const std::size_t expected = static_cast<std::size_t>(width) * height * 4u;
  if (width == 0 || height == 0 || rgba.size() != expected) {
    return false;
  }

  //Prepend filter byte 0 (None) to each scanline before zlib compression
  const std::size_t stride = static_cast<std::size_t>(width) * 4u;
  std::vector<std::uint8_t> raw(static_cast<std::size_t>(height) * (stride + 1u));
  for (std::uint32_t y = 0; y < height; ++y) {
    const std::size_t dst = static_cast<std::size_t>(y) * (stride + 1u);
    raw[dst] = 0;
    std::memcpy(raw.data() + dst + 1u, rgba.data() + static_cast<std::size_t>(y) * stride, stride);
  }

  uLongf comp_bound = compressBound(static_cast<uLong>(raw.size()));
  std::vector<std::uint8_t> compressed(comp_bound);
  const int zrc = compress2(
      compressed.data(),
      &comp_bound,
      raw.data(),
      static_cast<uLong>(raw.size()),
      Z_BEST_SPEED
  );
  if (zrc != Z_OK) {
    return false;
  }
  compressed.resize(comp_bound);

  std::vector<std::uint8_t> png;
  png.reserve(compressed.size() + 64u);

  const std::uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  png.insert(png.end(), sig, sig + 8);

  std::vector<std::uint8_t> ihdr;
  ihdr.reserve(13);
  appendBe32(ihdr, width);
  appendBe32(ihdr, height);
  ihdr.push_back(8);  // 8-bit depth
  ihdr.push_back(6);  // RGBA color type
  ihdr.push_back(0);  // deflate compression
  ihdr.push_back(0);  // adaptive filtering
  ihdr.push_back(0);  // non-interlaced
  writeChunk(png, "IHDR", ihdr.data(), static_cast<std::uint32_t>(ihdr.size()));
  writeChunk(png, "IDAT", compressed.data(), static_cast<std::uint32_t>(compressed.size()));
  writeChunk(png, "IEND", nullptr, 0);

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    return false;
  }
  ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
  return ofs.good();
}

double computeRgbaPsnr(const std::vector<std::uint8_t>& a,
                       const std::vector<std::uint8_t>& b) {
  if (a.size() != b.size() || a.empty() || (a.size() % 4u) != 0u) {
    return 0.0;
  }
  double mse_sum = 0.0;
  const std::size_t pixels = a.size() / 4u;
  for (std::size_t i = 0; i < pixels; ++i) {
    for (int c = 0; c < 3; ++c) {
      const double diff = static_cast<double>(a[i * 4u + static_cast<std::size_t>(c)])
          - static_cast<double>(b[i * 4u + static_cast<std::size_t>(c)]);
      mse_sum += diff * diff;
    }
  }
  const double mse = mse_sum / (static_cast<double>(pixels) * 3.0);
  if (mse <= 1e-12) {
    return 99.0;
  }
  return 10.0 * std::log10((255.0 * 255.0) / mse);
}

}  // namespace mpbr
