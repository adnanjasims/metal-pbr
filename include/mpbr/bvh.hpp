#pragma once

#include "mpbr/math3d.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace mpbr {

struct BvhHit {
  std::uint32_t item_index{0};
  float t{0.0f};
};

/**
 * Binned Surface Area Heuristic (SAH) Bounding Volume Hierarchy over world-space
 * AABBs. Accelerates both hierarchical view-frustum culling and ray intersection.
 */
class SahBvh {
 public:
  void build(const std::vector<Aabb>& bounds);

  /// Collects indices of all AABBs intersecting frustum while skipping culled subtrees.
  [[nodiscard]] std::vector<std::uint32_t> cullFrustum(const Frustum& frustum,
                                                       std::uint32_t* nodes_visited = nullptr) const;

  /// Finds the closest AABB hit along ray in [t_min, t_max].
  [[nodiscard]] std::optional<BvhHit> intersectRay(const Ray& ray, float t_min = 0.001f,
                                                   float t_max = 1e6f) const;

  [[nodiscard]] std::size_t nodeCount() const noexcept { return nodes_.size(); }
  [[nodiscard]] bool empty() const noexcept { return nodes_.empty(); }

 private:
  struct Node {
    Aabb bounds{};
    std::uint32_t left_or_first{0};
    std::uint32_t right_child{0};
    std::uint32_t count{0};  //> 0 means leaf node; 0 means internal node with left_or_first and right_child
  };

  std::uint32_t buildRecursive(std::uint32_t start, std::uint32_t count);

  std::vector<Aabb> source_bounds_;
  std::vector<std::uint32_t> indices_;
  std::vector<Node> nodes_;
};

}  // namespace mpbr
