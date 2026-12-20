#include "mpbr/mesh.hpp"

#include <cmath>

namespace mpbr {

Mesh makeUvSphere(float radius, int stacks, int slices) {
  Mesh mesh;
  for (int i = 0; i <= stacks; ++i) {
    const float v = static_cast<float>(i) / static_cast<float>(stacks);
    const float phi = v * kPi;
    const float sin_p = std::sin(phi);
    const float cos_p = std::cos(phi);

    for (int j = 0; j <= slices; ++j) {
      const float u = static_cast<float>(j) / static_cast<float>(slices);
      const float theta = u * 2.0f * kPi;
      const Vec3 n{sin_p * std::cos(theta), cos_p, sin_p * std::sin(theta)};
      mesh.vertices.push_back(Vertex{n * radius, n, {u, v}});
    }
  }

  const int ring = slices + 1;
  for (int i = 0; i < stacks; ++i) {
    for (int j = 0; j < slices; ++j) {
      const auto a = static_cast<std::uint32_t>(i * ring + j);
      const auto b = static_cast<std::uint32_t>((i + 1) * ring + j);
      const auto c = static_cast<std::uint32_t>((i + 1) * ring + j + 1);
      const auto d = static_cast<std::uint32_t>(i * ring + j + 1);
      //counter-clockwise outward winding
      mesh.indices.push_back(a); mesh.indices.push_back(d); mesh.indices.push_back(b);
      mesh.indices.push_back(d); mesh.indices.push_back(c); mesh.indices.push_back(b);
    }
  }
  mesh.recomputeBounds();
  return mesh;
}

Mesh makeBox(const Vec3& h) {
  Mesh mesh;
  auto addFace = [&](Vec3 n, Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3) {
    const auto base = static_cast<std::uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back({p0, n, {0.0f, 0.0f}});
    mesh.vertices.push_back({p1, n, {1.0f, 0.0f}});
    mesh.vertices.push_back({p2, n, {1.0f, 1.0f}});
    mesh.vertices.push_back({p3, n, {0.0f, 1.0f}});
    mesh.indices.push_back(base + 0); mesh.indices.push_back(base + 1); mesh.indices.push_back(base + 2);
    mesh.indices.push_back(base + 0); mesh.indices.push_back(base + 2); mesh.indices.push_back(base + 3);
  };

  addFace({0, 0, 1},  {-h.x, -h.y, h.z}, {h.x, -h.y, h.z}, {h.x, h.y, h.z}, {-h.x, h.y, h.z});
  addFace({0, 0, -1}, {h.x, -h.y, -h.z}, {-h.x, -h.y, -h.z}, {-h.x, h.y, -h.z}, {h.x, h.y, -h.z});
  addFace({1, 0, 0},  {h.x, -h.y, h.z}, {h.x, -h.y, -h.z}, {h.x, h.y, -h.z}, {h.x, h.y, h.z});
  addFace({-1, 0, 0}, {-h.x, -h.y, -h.z}, {-h.x, -h.y, h.z}, {-h.x, h.y, h.z}, {-h.x, h.y, -h.z});
  addFace({0, 1, 0},  {-h.x, h.y, h.z}, {h.x, h.y, h.z}, {h.x, h.y, -h.z}, {-h.x, h.y, -h.z});
  addFace({0, -1, 0}, {-h.x, -h.y, -h.z}, {h.x, -h.y, -h.z}, {h.x, -h.y, h.z}, {-h.x, -h.y, h.z});
  mesh.recomputeBounds();
  return mesh;
}

Mesh makeGroundPlane(float half_extent, int subdivisions) {
  Mesh mesh;
  const int n = std::max(1, subdivisions);
  const float step = (2.0f * half_extent) / static_cast<float>(n);
  for (int z = 0; z <= n; ++z) {
    for (int x = 0; x <= n; ++x) {
      const float px = -half_extent + static_cast<float>(x) * step;
      const float pz = -half_extent + static_cast<float>(z) * step;
      const float u = static_cast<float>(x) / static_cast<float>(n);
      const float v = static_cast<float>(z) / static_cast<float>(n);
      mesh.vertices.push_back({{px, 0.0f, pz}, {0.0f, 1.0f, 0.0f}, {u, v}});
    }
  }
  const int row = n + 1;
  for (int z = 0; z < n; ++z) {
    for (int x = 0; x < n; ++x) {
      const auto a = static_cast<std::uint32_t>(z * row + x);
      const auto b = static_cast<std::uint32_t>((z + 1) * row + x);
      const auto c = static_cast<std::uint32_t>((z + 1) * row + x + 1);
      const auto d = static_cast<std::uint32_t>(z * row + x + 1);
      //Outward +Y counter-clockwise winding
      mesh.indices.push_back(a); mesh.indices.push_back(b); mesh.indices.push_back(c);
      mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(d);
    }
  }
  mesh.recomputeBounds();
  return mesh;
}

Mesh makeTorus(float major_r, float minor_r, int segs_major, int segs_minor) {
  Mesh mesh;
  for (int i = 0; i <= segs_major; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(segs_major);
    const float theta = u * 2.0f * kPi;
    const float ct = std::cos(theta);
    const float st = std::sin(theta);

    for (int j = 0; j <= segs_minor; ++j) {
      const float v = static_cast<float>(j) / static_cast<float>(segs_minor);
      const float phi = v * 2.0f * kPi;
      const float cp = std::cos(phi);
      const float sp = std::sin(phi);

      const float r = major_r + minor_r * cp;
      const Vec3 pos{r * ct, minor_r * sp, r * st};
      const Vec3 center{major_r * ct, 0.0f, major_r * st};
      const Vec3 norm = normalize(pos - center);
      mesh.vertices.push_back({pos, norm, {u, v}});
    }
  }
  const int stride = segs_minor + 1;
  for (int i = 0; i < segs_major; ++i) {
    for (int j = 0; j < segs_minor; ++j) {
      const auto a = static_cast<std::uint32_t>(i * stride + j);
      const auto b = static_cast<std::uint32_t>((i + 1) * stride + j);
      const auto c = static_cast<std::uint32_t>((i + 1) * stride + j + 1);
      const auto d = static_cast<std::uint32_t>(i * stride + j + 1);
      //Outward counter-clockwise winding
      mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(b);
      mesh.indices.push_back(a); mesh.indices.push_back(d); mesh.indices.push_back(c);
    }
  }
  mesh.recomputeBounds();
  return mesh;
}

}  // namespace mpbr
