#include "mpbr/bvh.hpp"

#include <algorithm>
#include <array>
#include <limits>

namespace mpbr {

namespace {

constexpr int kSahBins = 8;
constexpr std::uint32_t kLeafThreshold = 4;

struct Bin {
  Aabb bounds{};
  std::uint32_t count{0};
};

}  // namespace

void SahBvh::build(const std::vector<Aabb>& bounds) {
  nodes_.clear();
  source_bounds_ = bounds;
  indices_.resize(bounds.size());
  for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(bounds.size()); ++i) {
    indices_[i] = i;
  }
  if (bounds.empty()) {
    return;
  }
  nodes_.reserve(bounds.size() * 2);
  (void)buildRecursive(0, static_cast<std::uint32_t>(bounds.size()));
}

std::uint32_t SahBvh::buildRecursive(std::uint32_t start, std::uint32_t count) {
  const auto node_idx = static_cast<std::uint32_t>(nodes_.size());
  nodes_.push_back(Node{});

  Aabb node_bounds;
  Aabb centroid_bounds;
  for (std::uint32_t i = start; i < start + count; ++i) {
    const Aabb& b = source_bounds_[indices_[i]];
    node_bounds.expand(b);
    centroid_bounds.expand(b.centroid());
  }
  nodes_[node_idx].bounds = node_bounds;

  if (count <= kLeafThreshold) {
    nodes_[node_idx].left_or_first = start;
    nodes_[node_idx].count = count;
    return node_idx;
  }

  // Evaluate binned SAH split cost across all three world axes
  const float parent_area = std::max(kEps, node_bounds.surfaceArea());
  float best_cost = static_cast<float>(count);  // leaf cost baseline
  int best_axis= -1;
  float best_split_pos = 0.0f;

  for (int axis = 0; axis < 3; ++axis) {
    const float lo = centroid_bounds.min[axis];
    const float hi = centroid_bounds.max[axis];
    const float span = hi - lo;
    if (span < 1e-5f) {
      continue;
    }

    std::array<Bin, kSahBins> bins{};
    const float scale = static_cast<float>(kSahBins) / span;
    for (std::uint32_t i = start; i < start + count; ++i) {
      const Aabb& b = source_bounds_[indices_[i]];
      int bi = static_cast<int>((b.centroid()[axis] - lo) * scale);
      bi = std::clamp(bi, 0, kSahBins - 1);
      bins[static_cast<std::size_t>(bi)].count++;
      bins[static_cast<std::size_t>(bi)].bounds.expand(b);
    }

    //prefix and suffix sweeps for exact binned SAH cost
    std::array<Aabb, kSahBins - 1> left_box{};
    std::array<std::uint32_t, kSahBins - 1> left_cnt{};
    Aabb accum_l;
    std::uint32_t cnt_l = 0;
    for (int i = 0; i < kSahBins - 1; ++i) {
      cnt_l += bins[static_cast<std::size_t>(i)].count;
      accum_l.expand(bins[static_cast<std::size_t>(i)].bounds);
      left_box[static_cast<std::size_t>(i)] = accum_l;
      left_cnt[static_cast<std::size_t>(i)] = cnt_l;
    }

    Aabb accum_r;
    std::uint32_t cnt_r = 0;
    for (int i = kSahBins - 2; i >= 0; --i) {
      cnt_r += bins[static_cast<std::size_t>(i + 1)].count;
      accum_r.expand(bins[static_cast<std::size_t>(i + 1)].bounds);
      const std::uint32_t lc = left_cnt[static_cast<std::size_t>(i)];
      if (lc == 0 || cnt_r == 0) {
        continue;
      }
      const float cost = 0.5f
          + (left_box[static_cast<std::size_t>(i)].surfaceArea() * static_cast<float>(lc)
             + accum_r.surfaceArea() * static_cast<float>(cnt_r))
                / parent_area;
      if (cost < best_cost) {
        best_cost = cost;
        best_axis = axis;
        best_split_pos = lo + (static_cast<float>(i + 1) / static_cast<float>(kSahBins)) * span;
      }
    }
  }

  if (best_axis < 0) {
    nodes_[node_idx].left_or_first = start;
    nodes_[node_idx].count = count;
    return node_idx;
  }

  auto mid_it = std::partition(
      indices_.begin() + static_cast<std::ptrdiff_t>(start),
      indices_.begin() + static_cast<std::ptrdiff_t>(start + count),
      [&](std::uint32_t idx) { return source_bounds_[idx].centroid()[best_axis] < best_split_pos; }
  );
  auto left_count = static_cast<std::uint32_t>(
      mid_it - (indices_.begin() + static_cast<std::ptrdiff_t>(start))
  );
  if (left_count == 0 || left_count == count) {
    left_count = count / 2;
  }

  const std::uint32_t left_idx = buildRecursive(start, left_count);
  const std::uint32_t right_idx = buildRecursive(start + left_count, count - left_count);
  nodes_[node_idx].left_or_first = left_idx;
  nodes_[node_idx].right_child = right_idx;
  nodes_[node_idx].count = 0;
  return node_idx;
}

std::vector<std::uint32_t> SahBvh::cullFrustum(const Frustum& frustum,
                                               std::uint32_t* nodes_visited) const {
  std::vector<std::uint32_t> visible;
  if (nodes_.empty()) {
    return visible;
  }
  std::vector<std::uint32_t> stack;
  stack.reserve(64);
  stack.push_back(0);
  std::uint32_t visited = 0;

  while (!stack.empty()) {
    const std::uint32_t idx = stack.back();
    stack.pop_back();
    ++visited;
    const Node& n = nodes_[idx];
    if (!frustum.intersects(n.bounds)) {
      continue;
    }
    if (n.count > 0) {
      for (std::uint32_t i = n.left_or_first; i < n.left_or_first + n.count; ++i) {
        const std::uint32_t item = indices_[i];
        if (frustum.intersects(source_bounds_[item])) {
          visible.push_back(item);
        }
      }
    } else {
      stack.push_back(n.right_child);
      stack.push_back(n.left_or_first);
    }
  }
  if (nodes_visited != nullptr) {
    *nodes_visited = visited;
  }
  return visible;
}

std::optional<BvhHit> SahBvh::intersectRay(const Ray& ray, float t_min, float t_max) const {
  if (nodes_.empty()) {
    return std::nullopt;
  }
  std::vector<std::uint32_t> stack;
  stack.reserve(64);
  stack.push_back(0);

  bool hit_any = false;
  BvhHit closest{};
  float best_t = t_max;

  while (!stack.empty()) {
    const std::uint32_t idx = stack.back();
    stack.pop_back();
    const Node& n = nodes_[idx];
    float box_t = 0.0f;
    if (!n.bounds.intersect(ray, t_min, best_t, box_t)) {
      continue;
    }
    if (n.count > 0) {
      for (std::uint32_t i = n.left_or_first; i < n.left_or_first + n.count; ++i) {
        const std::uint32_t item = indices_[i];
        float item_t = 0.0f;
        if (source_bounds_[item].intersect(ray, t_min, best_t, item_t) && item_t < best_t) {
          best_t = item_t;
          closest = BvhHit{item, item_t};
          hit_any = true;
        }
      }
    } else {
      stack.push_back(n.right_child);
      stack.push_back(n.left_or_first);
    }
  }
  return hit_any ? std::optional<BvhHit>{closest} : std::nullopt;
}

}  // namespace mpbr
