#pragma once

#include "mpbr/bvh.hpp"
#include "mpbr/mesh.hpp"

#include <cstdint>
#include <vector>

namespace mpbr {

struct Camera {
  Vec3 position{0.0f, 3.2f, 9.8f};
  Vec3 target{0.0f, 0.9f, 0.0f};
  Vec3 up{0.0f, 1.0f, 0.0f};
  float fov_y_deg{45.0f};
  float near_z{0.1f};
  float far_z{120.0f};

  [[nodiscard]] Mat4 viewMatrix() const noexcept {
    return Mat4::lookAt(position, target, up);
  }

  [[nodiscard]] Mat4 projMatrix(float aspect) const noexcept {
    return Mat4::perspectiveMetal(fov_y_deg * (kPi / 180.0f), aspect, near_z, far_z);
  }

  [[nodiscard]] Mat4 viewProjMatrix(float aspect) const noexcept {
    return projMatrix(aspect) * viewMatrix();
  }
};

struct DirectionalLight {
  Vec3 direction{-0.52f, -0.78f, -0.35f};  //Points from light toward scene
  Vec3 color{1.0f, 0.96f, 0.90f};
  float intensity{3.6f};
  float shadow_ortho_extent{13.0f};

  [[nodiscard]] Mat4 lightViewProj(const Vec3& focus_center = {0.0f, 0.5f, 0.0f}) const noexcept {
    const Vec3 dir = normalize(direction);
    const Vec3 eye = focus_center - dir * 24.0f;
    const Vec3 up_hint = (std::abs(dir.y) > 0.95f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    const Mat4 view = Mat4::lookAt(eye, focus_center, up_hint);
    const float e = shadow_ortho_extent;
    const Mat4 proj = Mat4::orthoMetal(-e, e, -e, e, 1.0f, 60.0f);
    return proj * view;
  }
};

/**
 * Container holding shared triangle meshes, per-instance transforms/materials,
 * lighting, and an SAH BVH over instance world-space AABBs.
 */
class Scene {
 public:
  std::uint32_t addMesh(Mesh mesh);
  void addInstance(std::uint32_t mesh_id, const Mat4& model, const Material& mat);
  void buildBvh();

  [[nodiscard]] const std::vector<Mesh>& meshes() const noexcept { return meshes_; }
  [[nodiscard]] const std::vector<RenderInstance>& instances() const noexcept { return instances_; }
  [[nodiscard]] const SahBvh& bvh() const noexcept { return bvh_; }

  Camera camera{};
  DirectionalLight sun{};
  Vec3 sky_zenith{0.18f, 0.30f, 0.52f};
  Vec3 sky_horizon{0.58f, 0.68f, 0.78f};
  Vec3 ground_bounce{0.11f, 0.10f, 0.09f};

  /// Curated PBR showcase with metallic/roughness material matrix, hero torus, pillars, and shadows.
  static Scene makePbrShowcase();

  /// Large instanced world spread over wide frustum to benchmark SAH BVH culling and GPU instancing.
  static Scene makeStressScene(std::uint32_t instance_count = 4000);

 private:
  std::vector<Mesh> meshes_;
  std::vector<RenderInstance> instances_;
  SahBvh bvh_;
};

}  // namespace mpbr
