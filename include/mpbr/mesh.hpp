#pragma once

#include "mpbr/math3d.hpp"

#include <cstdint>
#include <vector>

namespace mpbr {

struct Vertex {
  Vec3 position{};
  Vec3 normal{0.0f, 1.0f, 0.0f};
  Vec2 uv{};
};

struct Material {
  Vec3 albedo{0.8f, 0.8f, 0.8f};
  float metallic{0.0f};
  float roughness{0.5f};
  float ao{1.0f};
};

struct Mesh {
  std::vector<Vertex> vertices;
  std::vector<std::uint32_t> indices;
  Aabb local_bounds{};

  void recomputeBounds() noexcept {
    local_bounds = Aabb{};
    for (const auto& v : vertices) {
      local_bounds.expand(v.position);
    }
  }
};

struct RenderInstance {
  std::uint32_t mesh_id{0};
  Mat4 model{Mat4::identity()};
  Mat4 normal_matrix{Mat4::identity()};
  Material material{};
  Aabb world_bounds{};
};

/// Procedural indexed triangle-mesh generators for PBR scenes and benchmarks.
Mesh makeUvSphere(float radius = 0.5f, int stacks = 24, int slices = 36);
Mesh makeBox(const Vec3& half_extents = {0.5f, 0.5f, 0.5f});
Mesh makeGroundPlane(float half_extent = 12.0f, int subdivisions = 8);
Mesh makeTorus(float major_r = 0.75f, float minor_r = 0.25f, int segs_major = 36, int segs_minor = 18);

}  // namespace mpbr
