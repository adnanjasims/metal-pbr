#include "mpbr/bvh.hpp"
#include "mpbr/cpu_rasterizer.hpp"
#include "mpbr/math3d.hpp"
#include "mpbr/mesh.hpp"
#include "mpbr/metal_renderer.hpp"
#include "mpbr/png_writer.hpp"
#include "mpbr/scene.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <unordered_set>

namespace mpbr {
namespace {

TEST(Math3dTest, PerspectiveMetalMapsNearToZeroAndFarToOne) {
  const float near_z = 0.25f;
  const float far_z = 80.0f;
  const Mat4 proj = Mat4::perspectiveMetal(kPi * 0.25f, 16.0f / 9.0f, near_z, far_z);

  const Vec4 p_near = proj.mulVec4({0.0f, 0.0f, -near_z, 1.0f});
  const Vec4 p_far = proj.mulVec4({0.0f, 0.0f, -far_z, 1.0f});
  EXPECT_NEAR(p_near.z / p_near.w, 0.0f, 1e-5f);
  EXPECT_NEAR(p_far.z / p_far.w, 1.0f, 1e-5f);
}

TEST(Math3dTest, OrthoMetalMapsDepthBoundsCorrectly) {
  const Mat4 ortho = Mat4::orthoMetal(-10.0f, 10.0f, -10.0f, 10.0f, 1.0f, 51.0f);
  const Vec4 p_near = ortho.mulVec4({0.0f, 0.0f, -1.0f, 1.0f});
  const Vec4 p_mid = ortho.mulVec4({0.0f, 0.0f, -26.0f, 1.0f});
  const Vec4 p_far = ortho.mulVec4({0.0f, 0.0f, -51.0f, 1.0f});
  EXPECT_NEAR(p_near.z, 0.0f, 1e-5f);
  EXPECT_NEAR(p_mid.z, 0.5f, 1e-5f);
  EXPECT_NEAR(p_far.z, 1.0f, 1e-5f);
}

TEST(Math3dTest, NormalMatrixPreservesOrthogonalityUnderNonUniformScale) {
  const Mat4 m = Mat4::scale({2.0f, 0.5f, 1.0f});
  const Mat4 nm = m.normalMatrix();
  const Vec3 tangent = normalize(m.mulDir({1.0f, 1.0f, 0.0f}));
  const Vec3 normal = normalize(nm.mulDir({-1.0f, 1.0f, 0.0f}));
  EXPECT_NEAR(dot(tangent, normal), 0.0f, 1e-5f);
}

TEST(Math3dTest, QuaternionRotationAndSlerpMidpoint) {
  const Quat q0 = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, 0.0f);
  const Quat q1 = Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, kPi * 0.5f);
  const Quat mid = Quat::slerp(q0, q1, 0.5f);

  const Vec3 rot90 = q1.rotate({1.0f, 0.0f, 0.0f});
  EXPECT_NEAR(rot90.x, 0.0f, 1e-5f);
  EXPECT_NEAR(rot90.z, -1.0f, 1e-5f);

  const Vec3 rot45 = mid.rotate({1.0f, 0.0f, 0.0f});
  EXPECT_NEAR(rot45.x, std::sqrt(0.5f), 1e-5f);
  EXPECT_NEAR(rot45.z, -std::sqrt(0.5f), 1e-5f);
}

TEST(Math3dTest, FrustumAcceptsInFrontAndRejectsBehindCamera) {
  Camera cam;
  cam.position = {0.0f, 2.0f, 10.0f};
  cam.target = {0.0f, 2.0f, 0.0f};
  const Frustum f = Frustum::fromMetalViewProj(cam.viewProjMatrix(16.0f / 9.0f));

  const Aabb visible{{-0.5f, 1.5f, -0.5f}, {0.5f, 2.5f, 0.5f}};
  const Aabb behind{{-0.5f, 1.5f, 15.0f}, {0.5f, 2.5f, 16.0f}};
  const Aabb far_left{{-40.0f, 1.5f, -0.5f}, {-38.0f, 2.5f, 0.5f}};

  EXPECT_TRUE(f.intersects(visible));
  EXPECT_FALSE(f.intersects(behind));
  EXPECT_FALSE(f.intersects(far_left));
}

TEST(MeshTest, ProceduralMeshesHaveValidIndicesAndUnitNormals) {
  const Mesh meshes[4] = {
      makeUvSphere(0.5f, 12, 18),
      makeBox({0.5f, 0.5f, 0.5f}),
      makeGroundPlane(5.0f, 4),
      makeTorus(0.8f, 0.25f, 24, 12),
  };
  for (const auto& m : meshes) {
    ASSERT_FALSE(m.vertices.empty());
    ASSERT_EQ(m.indices.size() % 3u, 0u);
    for (const std::uint32_t idx : m.indices) {
      EXPECT_LT(idx, m.vertices.size());
    }
    for (const auto& v : m.vertices) {
      EXPECT_NEAR(length(v.normal), 1.0f, 1e-4f);
    }
  }
}

TEST(SahBvhTest, FrustumCullingMatchesBruteForceExactly) {
  std::mt19937 rng(42u);
  std::uniform_real_distribution<float> pos(-80.0f, 80.0f);
  std::uniform_real_distribution<float> rad(0.3f, 2.2f);

  std::vector<Aabb> boxes;
  boxes.reserve(600);
  for (int i = 0; i < 600; ++i) {
    const Vec3 c{pos(rng), pos(rng) * 0.2f, pos(rng)};
    const float r = rad(rng);
    boxes.push_back(Aabb{c - Vec3{r, r, r}, c + Vec3{r, r, r}});
  }

  SahBvh bvh;
  bvh.build(boxes);
  ASSERT_GT(bvh.nodeCount(), 10u);

  Camera cam;
  cam.position = {0.0f, 8.0f, 22.0f};
  cam.target = {0.0f, 0.0f, 0.0f};
  const Frustum f = Frustum::fromMetalViewProj(cam.viewProjMatrix(16.0f / 9.0f));

  std::uint32_t visited = 0;
  std::vector<std::uint32_t> bvh_vis = bvh.cullFrustum(f, &visited);
  std::sort(bvh_vis.begin(), bvh_vis.end());

  std::vector<std::uint32_t> brute_vis;
  for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(boxes.size()); ++i) {
    if (f.intersects(boxes[i])) {
      brute_vis.push_back(i);
    }
  }

  EXPECT_EQ(bvh_vis, brute_vis);
  //Ensure hierarchical pruning skips a meaningful fraction of tree nodes
  EXPECT_LT(visited, static_cast<std::uint32_t>(boxes.size()));
}

TEST(SahBvhTest, RayIntersectionFindsClosestHit) {
  std::vector<Aabb> boxes = {
      {{-1.0f, -1.0f, -12.0f}, {1.0f, 1.0f, -10.0f}},
      {{-1.0f, -1.0f, -5.0f},  {1.0f, 1.0f, -3.0f}},
      {{10.0f, 10.0f, -5.0f},  {12.0f, 12.0f, -3.0f}},
  };
  SahBvh bvh;
  bvh.build(boxes);

  const Ray ray{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}};
  const auto hit = bvh.intersectRay(ray);
  ASSERT_TRUE(hit.has_value());
  EXPECT_EQ(hit->item_index, 1u);
  EXPECT_NEAR(hit->t, 3.0f, 1e-4f);

  const Ray miss{{0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
  EXPECT_FALSE(bvh.intersectRay(miss).has_value());
}

TEST(PbrShadingTest, OutputRemainsFiniteBoundedAndRespondsToShadow) {
  DirectionalLight sun;
  sun.direction = normalize({-0.5f, -0.8f, -0.3f});
  sun.intensity = 4.0f;

  const Material mat{{0.8f, 0.3f, 0.2f}, 0.2f, 0.35f, 1.0f};
  const Vec3 lit = evaluatePbrColor(
      {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 3.0f, 5.0f},
      mat, sun, 1.0f, {0.2f, 0.3f, 0.5f}, {0.6f, 0.7f, 0.8f}, {0.1f, 0.1f, 0.1f}
  );
  const Vec3 shadowed = evaluatePbrColor(
      {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 3.0f, 5.0f},
      mat, sun, 0.0f, {0.2f, 0.3f, 0.5f}, {0.6f, 0.7f, 0.8f}, {0.1f, 0.1f, 0.1f}
  );

  for (int c = 0; c < 3; ++c) {
    EXPECT_TRUE(std::isfinite(lit[c]));
    EXPECT_GE(lit[c], 0.0f);
    EXPECT_LE(lit[c], 1.0f);
    EXPECT_GT(lit[c], shadowed[c]);
  }
}

TEST(CpuRasterizerTest, ShowcaseProducesNonUniformShadedImage) {
  const Scene scene = Scene::makePbrShowcase();
  CpuPbrRasterizer raster;
  CpuRasterConfig cfg{};
  cfg.width = 240;
  cfg.height = 135;
  cfg.shadow_size = 256;

  RenderStats stats{};
  const Framebuffer fb = raster.render(scene, cfg, &stats);
  ASSERT_EQ(fb.rgba.size(), static_cast<std::size_t>(cfg.width) * cfg.height * 4u);
  EXPECT_GT(stats.visible_instances, 10u);
  EXPECT_GT(stats.triangles_submitted, 1000u);

  //Verify pixel diversity (not flat or black)
  std::uint8_t min_r = 255;
  std::uint8_t max_r = 0;
  for (std::size_t i = 0; i < fb.rgba.size(); i += 4u) {
    min_r = std::min(min_r, fb.rgba[i]);
    max_r = std::max(max_r, fb.rgba[i]);
  }
  EXPECT_GT(max_r - min_r, 80);
}

TEST(CpuRasterizerTest, DirectionalShadowMapDarkensOccludedFloor) {
  Scene scene;
  scene.camera.position = {0.0f, 5.0f, 6.0f};
  scene.camera.target = {0.0f, 0.0f, 0.0f};
  scene.sun.direction = normalize({0.0f, -1.0f, 0.0f});
  scene.sun.shadow_ortho_extent = 6.0f;

  const std::uint32_t floor_id = scene.addMesh(makeGroundPlane(5.0f, 2));
  const std::uint32_t occluder_id = scene.addMesh(makeBox({1.2f, 0.2f, 1.2f}));
  scene.addInstance(floor_id, Mat4::identity(), Material{{0.8f, 0.8f, 0.8f}, 0.0f, 0.9f, 1.0f});
  scene.addInstance(occluder_id, Mat4::translate({0.0f, 2.2f, 0.0f}),
                    Material{{0.8f, 0.2f, 0.2f}, 0.0f, 0.5f, 1.0f});
  scene.buildBvh();

  CpuPbrRasterizer raster;
  CpuRasterConfig cfg{};
  cfg.width = 160;
  cfg.height = 120;
  cfg.shadow_size = 256;

  cfg.enable_shadows = true;
  const Framebuffer with_shadow = raster.render(scene, cfg);
  cfg.enable_shadows = false;
  const Framebuffer no_shadow = raster.render(scene, cfg);

  const auto lumaSum = [](const Framebuffer& f) {
    double s = 0.0;
    for (std::size_t i = 0; i < f.rgba.size(); i += 4u) {
      s += static_cast<double>(f.rgba[i]) + f.rgba[i + 1] + f.rgba[i + 2];
    }
    return s;
  };
  EXPECT_LT(lumaSum(with_shadow), lumaSum(no_shadow) * 0.985);
}

TEST(PngWriterTest, WritesValidPngSignatureAndPsnrMetric) {
  const std::string tmp = (std::filesystem::temp_directory_path() / "mpbr_test_out.png").string();
  std::vector<std::uint8_t> rgba(16 * 16 * 4, 180);
  ASSERT_TRUE(writeRgbaPng(tmp, 16, 16, rgba));

  std::ifstream ifs(tmp, std::ios::binary);
  ASSERT_TRUE(ifs.good());
  std::uint8_t sig[8]{};
  ifs.read(reinterpret_cast<char*>(sig), 8);
  const std::uint8_t expected[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(sig[i], expected[i]);
  }
  std::filesystem::remove(tmp);

  std::vector<std::uint8_t> noisy = rgba;
  noisy[0] = 185;
  EXPECT_GE(computeRgbaPsnr(rgba, rgba), 90.0);
  EXPECT_GT(computeRgbaPsnr(rgba, noisy), 40.0);
}

TEST(StressSceneTest, CullingRejectsMajorityOfOutOfFrustumInstances) {
  const Scene stress = Scene::makeStressScene(2000);
  const Frustum f = Frustum::fromMetalViewProj(stress.camera.viewProjMatrix(16.0f / 9.0f));
  std::uint32_t visited = 0;
  const auto visible = stress.bvh().cullFrustum(f, &visited);
  EXPECT_GT(visible.size(), 50u);
  EXPECT_LT(visible.size(), 1200u);
}

TEST(MetalRendererTest, CompilesShadersAndMatchesCpuReferenceWhenGpuAvailable) {
  MetalPbrRenderer metal;
  if (!metal.isAvailable()) {
    GTEST_SKIP() << "Metal GPU unavailable in current environment: " << metal.lastError();
  }

  const Scene scene = Scene::makePbrShowcase();
  MetalRenderConfig mcfg{};
  mcfg.width = 320;
  mcfg.height = 180;
  mcfg.shadow_size = 1024;
  mcfg.warmup_frames = 1;
  mcfg.timed_frames = 3;

  RenderStats mstats{};
  const Framebuffer mfb = metal.render(scene, mcfg, &mstats);
  ASSERT_EQ(mfb.rgba.size(), static_cast<std::size_t>(mcfg.width) * mcfg.height * 4u);
  EXPECT_LE(mstats.draw_calls, scene.meshes().size());
  EXPECT_GT(mstats.gpu_ms, 0.0);

  CpuPbrRasterizer cpu;
  CpuRasterConfig ccfg{};
  ccfg.width = mcfg.width;
  ccfg.height = mcfg.height;
  ccfg.shadow_size = mcfg.shadow_size;
  const Framebuffer cfb = cpu.render(scene, ccfg);

  const double psnr = computeRgbaPsnr(mfb.rgba, cfb.rgba);
  EXPECT_GT(psnr, 28.0) << "Metal GPU vs CPU golden parity PSNR too low: " << psnr;
}

}  // namespace
}  // namespace mpbr
