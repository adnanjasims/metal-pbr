#include "mpbr/metal_renderer.hpp"

namespace mpbr {

struct MetalPbrRenderer::Impl {
  std::string error{"Apple Metal backend is only available on macOS"};
};

MetalPbrRenderer::MetalPbrRenderer() : impl_(new Impl()) {}
MetalPbrRenderer::~MetalPbrRenderer() { delete impl_; }

bool MetalPbrRenderer::isAvailable() const noexcept { return false; }
std::string MetalPbrRenderer::deviceName() const { return "Unavailable (non-macOS build)"; }
std::string MetalPbrRenderer::lastError() const { return impl_->error; }

Framebuffer MetalPbrRenderer::render(const Scene&, const MetalRenderConfig&, RenderStats*) {
  return Framebuffer{};
}

}  // namespace mpbr
