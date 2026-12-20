#pragma once

#include "mpbr/cpu_rasterizer.hpp"
#include "mpbr/scene.hpp"

#include <cstdint>
#include <string>

namespace mpbr {

struct MetalRenderConfig {
  std::uint32_t width{1280};
  std::uint32_t height{720};
  std::uint32_t shadow_size{2048};
  std::uint32_t warmup_frames{2};
  std::uint32_t timed_frames{10};
  bool enable_shadows{true};
};

/**
 * Native Apple Metal GPU PBR renderer implementing:
 *  - SAH BVH CPU frustum culling with draw-call collapsing into instanced batches
 *  - 2048x2048 depth32Float directional shadow map pass
 *  - Instanced Cook-Torrance GGX PBR + 3x3 PCF shadow pass with ACES filmic tone mapping
 *  - Hardware GPU command-buffer timestamping and offscreen RGBA readback
 */
class MetalPbrRenderer {
 public:
  MetalPbrRenderer();
  ~MetalPbrRenderer();

  MetalPbrRenderer(const MetalPbrRenderer&) = delete;
  MetalPbrRenderer& operator=(const MetalPbrRenderer&) = delete;

  [[nodiscard]] bool isAvailable() const noexcept;
  [[nodiscard]] std::string deviceName() const;
  [[nodiscard]] std::string lastError() const;

  [[nodiscard]] Framebuffer render(const Scene& scene, const MetalRenderConfig& cfg,
                                   RenderStats* stats = nullptr);

 private:
  struct Impl;
  Impl* impl_{nullptr};
};

}  // namespace mpbr
