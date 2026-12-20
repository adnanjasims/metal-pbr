#include "mpbr/cpu_rasterizer.hpp"
#include "mpbr/metal_renderer.hpp"
#include "mpbr/png_writer.hpp"
#include "mpbr/scene.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

void printUsage() {
  std::cout << "Usage: metal_pbr [options]\n"
            << "  --backend <metal|cpu|both>   Rendering backend (default: both)\n"
            << "  --scene <showcase|stress>    Scene preset (default: showcase)\n"
            << "  --width <px>                 Framebuffer width (default: 1280)\n"
            << "  --height <px>                Framebuffer height (default: 720)\n"
            << "  --instances <n>              Instance count for stress scene (default: 4000)\n"
            << "  --frames <n>                 Timed GPU frames for Metal benchmark (default: 30)\n"
            << "  --out <path.png>             Output PNG path (default: renders/showcase.png)\n";
}

void printStats(const std::string& label, const mpbr::RenderStats& s) {
  const double cull_pct = s.total_instances > 0
      ? 100.0 * static_cast<double>(s.total_instances - s.visible_instances)
            / static_cast<double>(s.total_instances)
      : 0.0;
  std::cout << std::fixed << std::setprecision(3);
  std::cout << "[" << label << "]\n"
            << "  Instances:   " << s.visible_instances << " / " << s.total_instances
            << " visible (" << std::setprecision(1) << cull_pct << "% culled, "
            << s.bvh_nodes_visited << " BVH nodes visited)\n"
            << "  Draw calls:  " << s.draw_calls << " (" << s.triangles_submitted << " tris submitted)\n"
            << std::setprecision(3)
            << "  BVH cull:    " << s.cull_ms << " ms\n";
  if (s.gpu_ms > 0.0) {
    const double fps = 1000.0 / s.gpu_ms;
    std::cout << "  Metal GPU:   " << s.gpu_ms << " ms/frame (" << std::setprecision(1) << fps
              << " FPS GPU-only, " << std::setprecision(3) << s.render_ms << " ms wall/frame)\n";
  } else {
    std::cout << "  Shadow pass: " << s.shadow_ms << " ms\n"
              << "  Rasterize:   " << s.render_ms << " ms\n"
              << "  Total CPU:   " << s.total_ms << " ms\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string backend = "both";
  std::string scene_name = "showcase";
  std::uint32_t width = 1280;
  std::uint32_t height = 720;
  std::uint32_t instances = 4000;
  std::uint32_t timed_frames = 30;
  std::string out_path = "renders/showcase.png";

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      printUsage();
      return 0;
    } else if (arg == "--backend" && i + 1 < argc) {
      backend = argv[++i];
    } else if (arg == "--scene" && i + 1 < argc) {
      scene_name = argv[++i];
    } else if (arg == "--width" && i + 1 < argc) {
      width = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--height" && i + 1 < argc) {
      height = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--instances" && i + 1 < argc) {
      instances = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--frames" && i + 1 < argc) {
      timed_frames = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    }
  }

  //Ensure output parent directory exists before saving PNGs
  const std::filesystem::path out_fs(out_path);
  if (out_fs.has_parent_path()) {
    std::filesystem::create_directories(out_fs.parent_path());
  }

  using Clock = std::chrono::steady_clock;
  const auto bvh_t0 = Clock::now();
  const mpbr::Scene scene = (scene_name == "stress")
      ? mpbr::Scene::makeStressScene(instances)
      : mpbr::Scene::makePbrShowcase();
  const auto bvh_t1 = Clock::now();
  const double scene_ms = std::chrono::duration<double, std::milli>(bvh_t1 - bvh_t0).count();

  std::cout << "metal-pbr | scene=" << scene_name << " (" << scene.instances().size()
            << " instances, " << scene.bvh().nodeCount() << " SAH BVH nodes, build+setup="
            << std::fixed << std::setprecision(2) << scene_ms << " ms) | "
            << width << "x" << height << "\n";

  mpbr::Framebuffer metal_fb;
  mpbr::Framebuffer cpu_fb;
  bool ran_metal = false;
  bool ran_cpu = false;

  if (backend == "metal" || backend == "both") {
    mpbr::MetalPbrRenderer metal;
    if (metal.isAvailable()) {
      std::cout << "Metal GPU device: " << metal.deviceName() << "\n";
      mpbr::MetalRenderConfig mcfg{};
      mcfg.width = width;
      mcfg.height = height;
      mcfg.shadow_size = 2048;
      mcfg.warmup_frames = 3;
      mcfg.timed_frames = timed_frames;

      mpbr::RenderStats mstats{};
      metal_fb = metal.render(scene, mcfg, &mstats);
      printStats("Apple Metal GPU", mstats);
      ran_metal = true;

      if (mpbr::writeRgbaPng(out_path, metal_fb.width, metal_fb.height, metal_fb.rgba)) {
        std::cout << "Wrote Metal render -> " << out_path << "\n";
      }
    } else {
      std::cout << "Apple Metal unavailable: " << metal.lastError() << "\n";
      if (backend == "metal") {
        return 1;
      }
    }
  }

  if (backend == "cpu" || backend == "both") {
    mpbr::CpuPbrRasterizer cpu;
    mpbr::CpuRasterConfig ccfg{};
    ccfg.width = width;
    ccfg.height = height;
    ccfg.shadow_size = (scene_name == "stress") ? 1024u : 2048u;
    ccfg.tile_size = 32;

    mpbr::RenderStats cstats{};
    cpu_fb = cpu.render(scene, ccfg, &cstats);
    printStats("CPU Tile Rasterizer", cstats);
    ran_cpu = true;

    std::string cpu_out = out_path;
    if (ran_metal) {
      const auto stem = out_fs.stem().string();
      const auto ext = out_fs.extension().string();
      cpu_out = (out_fs.parent_path() / (stem + "_cpu" + ext)).string();
    }
    if (mpbr::writeRgbaPng(cpu_out, cpu_fb.width, cpu_fb.height, cpu_fb.rgba)) {
      std::cout << "Wrote CPU render   -> " << cpu_out << "\n";
    }
  }

  if (ran_metal && ran_cpu) {
    const double psnr = mpbr::computeRgbaPsnr(metal_fb.rgba, cpu_fb.rgba);
    std::cout << std::fixed << std::setprecision(2)
              << "Golden parity (Metal GPU vs CPU reference): PSNR = " << psnr << " dB\n";
  }

  return 0;
}
