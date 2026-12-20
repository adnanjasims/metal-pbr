#pragma once

#include "mpbr/scene.hpp"

#include <cstdint>
#include <vector>

namespace mpbr {

struct RenderStats {
  std::uint32_t total_instances{0};
  std::uint32_t visible_instances{0};
  std::uint32_t bvh_nodes_visited{0};
  std::uint32_t draw_calls{0};
  std::uint64_t triangles_submitted{0};
  double cull_ms{0.0};
  double shadow_ms{0.0};
  double render_ms{0.0};
  double gpu_ms{0.0};
  double total_ms{0.0};
};

struct Framebuffer {
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::vector<std::uint8_t> rgba;
};

struct CpuRasterConfig {
  std::uint32_t width{1280};
  std::uint32_t height{720};
  std::uint32_t shadow_size{1024};
  std::uint32_t tile_size{32};
  std::uint32_t num_threads{0};  //0 = hardware_concurrency
  bool enable_shadows{true};
};

/// Evaluates Cook-Torrance GGX PBR shading + hemisphere IBL + ACES filmic tone mapping (shared math).
[[nodiscard]] Vec3 evaluatePbrColor(const Vec3& world_pos, const Vec3& normal, const Vec3& view_pos,
                                    const Material& mat, const DirectionalLight& sun,
                                    float shadow_factor, const Vec3& sky_zenith,
                                    const Vec3& sky_horizon, const Vec3& ground_bounce) noexcept;

/// Multi-threaded 32x32 tile-based C++20 reference PBR software rasterizer with PCF shadows.
class CpuPbrRasterizer {
 public:
  [[nodiscard]] Framebuffer render(const Scene& scene, const CpuRasterConfig& cfg,
                                   RenderStats* stats = nullptr) const;
};

}  // namespace mpbr
