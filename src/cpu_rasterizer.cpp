#include "mpbr/cpu_rasterizer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <thread>

namespace mpbr {

namespace {

inline float distributionGgx(float ndoth, float a2) noexcept {
  const float denom = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
  return a2 / std::max(kPi * denom * denom, 1e-6f);
}

inline float geometrySchlickGgx(float ndotx, float k) noexcept {
  return ndotx / std::max(ndotx * (1.0f - k) + k, 1e-6f);
}

inline Vec3 fresnelSchlick(float cos_theta, const Vec3& f0) noexcept {
  const float f = std::pow(std::clamp(1.0f - cos_theta, 0.0f, 1.0f), 5.0f);
  return {
      f0.x + (1.0f - f0.x) * f,
      f0.y + (1.0f - f0.y) * f,
      f0.z + (1.0f - f0.z) * f,
  };
}

inline Vec3 fresnelSchlickRoughness(float cos_theta, const Vec3& f0, float roughness) noexcept {
  const float inv_r = 1.0f - roughness;
  const Vec3 max_f0{std::max(inv_r, f0.x), std::max(inv_r, f0.y), std::max(inv_r, f0.z)};
  const float f = std::pow(std::clamp(1.0f - cos_theta, 0.0f, 1.0f), 5.0f);
  return {
      f0.x + (max_f0.x - f0.x) * f,
      f0.y + (max_f0.y - f0.y) * f,
      f0.z + (max_f0.z - f0.z) * f,
  };
}

inline Vec3 sampleSkyGradient(const Vec3& dir, const Vec3& sky_zenith,
                              const Vec3& sky_horizon, const Vec3& ground_bounce) noexcept {
  if (dir.y >= 0.0f) {
    const float t = std::pow(std::clamp(dir.y, 0.0f, 1.0f), 0.6f);
    return lerp(sky_horizon, sky_zenith, t);
  }
  const float t = std::clamp(-dir.y, 0.0f, 1.0f);
  return lerp(sky_horizon * 0.45f, ground_bounce, t);
}

inline Vec3 acesFilmicToneMap(const Vec3& c) noexcept {
  auto map = [](float x) noexcept {
    return std::clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
  };
  return {map(c.x), map(c.y), map(c.z)};
}

inline Vec3 linearToSrgb(const Vec3& c) noexcept {
  const float inv_gamma = 1.0f / 2.2f;
  return {
      std::pow(std::clamp(c.x, 0.0f, 1.0f), inv_gamma),
      std::pow(std::clamp(c.y, 0.0f, 1.0f), inv_gamma),
      std::pow(std::clamp(c.z, 0.0f, 1.0f), inv_gamma),
  };
}

inline std::uint8_t toByte(float v) noexcept {
  return static_cast<std::uint8_t>(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
}

inline float edgeFunction(float ax, float ay, float bx, float by, float cx, float cy) noexcept {
  return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
}

struct ProjectedTri {
  float sx[3];
  float sy[3];
  float ndc_z[3];
  float inv_w[3];
  Vec3 world_pos[3];
  Vec3 world_norm[3];
  Material material;
  int min_x;
  int min_y;
  int max_x;
  int max_y;
  float inv_area;
};

float sampleShadowPcf(const std::vector<float>& shadow_map, std::uint32_t shadow_size,
                      const Mat4& light_vp, const Vec3& world_pos, float ndotl) noexcept {
  const Vec4 lc = light_vp.mulVec4({world_pos.x, world_pos.y, world_pos.z, 1.0f});
  if (std::abs(lc.w) < 1e-6f) {
    return 1.0f;
  }
  const float inv_w = 1.0f / lc.w;
  const float ndc_x = lc.x * inv_w;
  const float ndc_y = lc.y * inv_w;
  const float depth = lc.z * inv_w;
  if (depth < 0.0f || depth > 1.0f) {
    return 1.0f;
  }
  const float u = ndc_x * 0.5f + 0.5f;
  const float v = 0.5f - ndc_y * 0.5f;
  if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) {
    return 1.0f;
  }

  const float bias = std::max(0.0028f * (1.0f - ndotl), 0.0008f);
  const float fx = u * static_cast<float>(shadow_size) - 0.5f;
  const float fy = v * static_cast<float>(shadow_size) - 0.5f;
  const int cx = static_cast<int>(std::floor(fx + 0.5f));
  const int cy = static_cast<int>(std::floor(fy + 0.5f));
  const int max_c = static_cast<int>(shadow_size) - 1;

  float lit = 0.0f;
  for (int dy = -1; dy <= 1; ++dy) {
    const int sy = std::clamp(cy + dy, 0, max_c);
    const std::size_t row = static_cast<std::size_t>(sy) * shadow_size;
    for (int dx = -1; dx <= 1; ++dx) {
      const int sx = std::clamp(cx + dx, 0, max_c);
      const float map_z = shadow_map[row + static_cast<std::size_t>(sx)];
      lit += (depth - bias <= map_z) ? 1.0f : 0.0f;
    }
  }
  return lit / 9.0f;
}

void rasterizeShadowMap(const Scene& scene, const Mat4& light_vp,
                        std::uint32_t shadow_size, std::vector<float>& depth_buf) {
  depth_buf.assign(static_cast<std::size_t>(shadow_size) * shadow_size, 1.0f);
  const float fsize = static_cast<float>(shadow_size);
  const int max_i = static_cast<int>(shadow_size) - 1;

  for (const auto& inst : scene.instances()) {
    const Mesh& mesh = scene.meshes()[inst.mesh_id];
    const Mat4 mvp = light_vp * inst.model;

    for (std::size_t idx = 0; idx + 2 < mesh.indices.size(); idx += 3) {
      float sx[3], sy[3], sz[3];
      bool clipped = false;
      for (int k = 0; k < 3; ++k) {
        const Vec3& p = mesh.vertices[mesh.indices[idx + static_cast<std::size_t>(k)]].position;
        const Vec4 c = mvp.mulVec4({p.x, p.y, p.z, 1.0f});
        if (c.w <= 1e-5f) {
          clipped = true;
          break;
        }
        const float inv_w = 1.0f / c.w;
        const float nx = c.x * inv_w;
        const float ny = c.y * inv_w;
        sz[k] = c.z * inv_w;
        sx[k] = (nx * 0.5f + 0.5f) * fsize;
        sy[k] = (0.5f - ny * 0.5f) * fsize;
      }
      if (clipped) {
        continue;
      }

      const float area = edgeFunction(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
      if (std::abs(area) < 1e-4f) {
        continue;
      }
      const float sign = (area > 0.0f) ? 1.0f : -1.0f;
      const float inv_area = 1.0f / area;

      const int min_x = std::clamp(static_cast<int>(std::floor(std::min({sx[0], sx[1], sx[2]}))), 0, max_i);
      const int max_x = std::clamp(static_cast<int>(std::ceil(std::max({sx[0], sx[1], sx[2]}))), 0, max_i);
      const int min_y = std::clamp(static_cast<int>(std::floor(std::min({sy[0], sy[1], sy[2]}))), 0, max_i);
      const int max_y = std::clamp(static_cast<int>(std::ceil(std::max({sy[0], sy[1], sy[2]}))), 0, max_i);

      for (int y = min_y; y <= max_y; ++y) {
        const float py = static_cast<float>(y) + 0.5f;
        const std::size_t row = static_cast<std::size_t>(y) * shadow_size;
        for (int x = min_x; x <= max_x; ++x) {
          const float px = static_cast<float>(x) + 0.5f;
          const float w0 = edgeFunction(sx[1], sy[1], sx[2], sy[2], px, py);
          const float w1 = edgeFunction(sx[2], sy[2], sx[0], sy[0], px, py);
          const float w2 = edgeFunction(sx[0], sy[0], sx[1], sy[1], px, py);
          if (w0 * sign >= 0.0f && w1 * sign >= 0.0f && w2 * sign >= 0.0f) {
            const float b0 = w0 * inv_area;
            const float b1 = w1 * inv_area;
            const float b2 = w2 * inv_area;
            const float z = b0 * sz[0] + b1 * sz[1] + b2 * sz[2];
            if (z >= 0.0f && z < depth_buf[row + static_cast<std::size_t>(x)]) {
              depth_buf[row + static_cast<std::size_t>(x)] = z;
            }
          }
        }
      }
    }
  }
}

}  // namespace

Vec3 evaluatePbrColor(const Vec3& world_pos, const Vec3& normal, const Vec3& view_pos,
                      const Material& mat, const DirectionalLight& sun,
                      float shadow_factor, const Vec3& sky_zenith,
                      const Vec3& sky_horizon, const Vec3& ground_bounce) noexcept {
  const Vec3 N = normalize(normal);
  const Vec3 V = normalize(view_pos - world_pos);
  const Vec3 L = normalize(-sun.direction);
  const Vec3 H = normalize(V + L);

  const float ndotv = std::max(dot(N, V), 1e-4f);
  const float ndotl = std::max(dot(N, L), 0.0f);
  const float ndoth = std::max(dot(N, H), 0.0f);
  const float hdotv = std::max(dot(H, V), 0.0f);

  const float rough = std::clamp(mat.roughness, 0.04f, 1.0f);
  const float metal = std::clamp(mat.metallic, 0.0f, 1.0f);
  const float alpha = rough * rough;
  const float a2 = alpha * alpha;
  const float k = ((rough + 1.0f) * (rough + 1.0f)) * 0.125f;

  const Vec3 f0 = lerp({0.04f, 0.04f, 0.04f}, mat.albedo, metal);
  const float d = distributionGgx(ndoth, a2);
  const float g = geometrySchlickGgx(ndotv, k) * geometrySchlickGgx(ndotl, k);
  const Vec3 f = fresnelSchlick(hdotv, f0);

  const Vec3 specular = (f * (d * g)) / std::max(4.0f * ndotv * ndotl, 1e-4f);
  const Vec3 kd = Vec3{1.0f - f.x, 1.0f - f.y, 1.0f - f.z} * (1.0f - metal);
  const Vec3 direct = (kd * mat.albedo * (1.0f / kPi) + specular)
      * sun.color * (sun.intensity * ndotl * shadow_factor);

  //Hemisphere ambient diffuse + glossy environment reflection for realistic metals
  const float hemi_t = std::clamp(N.y * 0.5f + 0.5f, 0.0f, 1.0f);
  const Vec3 sky_irrad = lerp(ground_bounce, lerp(sky_horizon, sky_zenith, std::max(N.y, 0.0f)), hemi_t);
  const Vec3 ambient_diff = sky_irrad * mat.albedo * ((1.0f - metal) * 0.52f * mat.ao);

  const Vec3 R = normalize(N * (2.0f * dot(N, V)) - V);
  const Vec3 env_spec = sampleSkyGradient(R, sky_zenith, sky_horizon, ground_bounce);
  const Vec3 f_env = fresnelSchlickRoughness(ndotv, f0, rough);
  const Vec3 ambient_spec = env_spec * f_env * ((1.0f - rough * 0.68f) * 0.72f * mat.ao);

  const Vec3 linear = direct + ambient_diff + ambient_spec;
  return linearToSrgb(acesFilmicToneMap(linear));
}

Framebuffer CpuPbrRasterizer::render(const Scene& scene, const CpuRasterConfig& cfg,
                                     RenderStats* stats) const {
  using Clock = std::chrono::steady_clock;
  const auto t_start = Clock::now();

  Framebuffer fb;
  fb.width = cfg.width;
  fb.height = cfg.height;
  fb.rgba.resize(static_cast<std::size_t>(cfg.width) * cfg.height * 4u);

  const float aspect = static_cast<float>(cfg.width) / static_cast<float>(cfg.height);
  const Mat4 vp = scene.camera.viewProjMatrix(aspect);
  const Mat4 light_vp = scene.sun.lightViewProj();

  // 1. Hierarchical SAH BVH frustum culling
  const auto t_cull0 = Clock::now();
  const Frustum frustum = Frustum::fromMetalViewProj(vp);
  std::uint32_t bvh_nodes_visited = 0;
  const std::vector<std::uint32_t> visible = scene.bvh().cullFrustum(frustum, &bvh_nodes_visited);
  const auto t_cull1 = Clock::now();

  // 2. Orthographic directional shadow depth pass
  const auto t_shad0 = Clock::now();
  std::vector<float> shadow_map;
  if (cfg.enable_shadows) {
    rasterizeShadowMap(scene, light_vp, cfg.shadow_size, shadow_map);
  }
  const auto t_shad1 = Clock::now();

  // 3. Transform visible triangles to screen space and bin into 32x32 tiles
  const auto t_rend0 = Clock::now();
  const float fw = static_cast<float>(cfg.width);
  const float fh = static_cast<float>(cfg.height);
  const int max_x_px = static_cast<int>(cfg.width) - 1;
  const int max_y_px = static_cast<int>(cfg.height) - 1;

  const std::uint32_t tile_sz = std::max(8u, cfg.tile_size);
  const std::uint32_t tiles_x = (cfg.width + tile_sz - 1u) / tile_sz;
  const std::uint32_t tiles_y = (cfg.height + tile_sz - 1u) / tile_sz;

  std::vector<ProjectedTri> tris;
  std::uint64_t submitted_tris = 0;

  struct ClipVert {
    Vec4 clip;
    Vec3 world_pos;
    Vec3 world_norm;
  };

  auto emitTriangle = [&](const ClipVert& v0, const ClipVert& v1, const ClipVert& v2,
                          const Material& mat) {
    const ClipVert cv[3] = {v0, v1, v2};
    ProjectedTri tri{};
    for (int k = 0; k < 3; ++k) {
      if (cv[k].clip.w <= 1e-6f) {
        return;
      }
      const float inv_w = 1.0f / cv[k].clip.w;
      tri.inv_w[k] = inv_w;
      tri.ndc_z[k] = cv[k].clip.z * inv_w;
      tri.sx[k] = (cv[k].clip.x * inv_w * 0.5f + 0.5f) * fw;
      tri.sy[k] = (0.5f - cv[k].clip.y * inv_w * 0.5f) * fh;
      tri.world_pos[k] = cv[k].world_pos;
      tri.world_norm[k] = cv[k].world_norm;
    }

    //With top-down screen Y, CCW front-facing triangles have positive edgeFunction area
    const float area = edgeFunction(tri.sx[0], tri.sy[0], tri.sx[1], tri.sy[1], tri.sx[2], tri.sy[2]);
    if (area <= 1e-4f) {
      return;
    }
    tri.inv_area = 1.0f / area;
    tri.material = mat;
    tri.min_x = std::clamp(static_cast<int>(std::floor(std::min({tri.sx[0], tri.sx[1], tri.sx[2]}))), 0, max_x_px);
    tri.max_x = std::clamp(static_cast<int>(std::ceil(std::max({tri.sx[0], tri.sx[1], tri.sx[2]}))), 0, max_x_px);
    tri.min_y = std::clamp(static_cast<int>(std::floor(std::min({tri.sy[0], tri.sy[1], tri.sy[2]}))), 0, max_y_px);
    tri.max_y = std::clamp(static_cast<int>(std::ceil(std::max({tri.sy[0], tri.sy[1], tri.sy[2]}))), 0, max_y_px);
    if (tri.min_x > tri.max_x || tri.min_y > tri.max_y) {
      return;
    }
    tris.push_back(tri);
  };

  for (const std::uint32_t inst_idx : visible) {
    const RenderInstance& inst = scene.instances()[inst_idx];
    const Mesh& mesh = scene.meshes()[inst.mesh_id];
    const Mat4 mvp = vp * inst.model;

    for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
      ++submitted_tris;
      ClipVert in_v[3];
      for (int k = 0; k < 3; ++k) {
        const Vertex& v = mesh.vertices[mesh.indices[i + static_cast<std::size_t>(k)]];
        in_v[k].clip = mvp.mulVec4({v.position.x, v.position.y, v.position.z, 1.0f});
        in_v[k].world_pos = inst.model.mulPoint(v.position);
        in_v[k].world_norm = normalize(inst.normal_matrix.mulDir(v.normal));
      }

      // Sutherland-Hodgman clip against Metal near plane (clip.z >= 0)
      ClipVert poly[4];
      int poly_n = 0;
      for (int k = 0; k < 3; ++k) {
        const ClipVert& a = in_v[k];
        const ClipVert& b = in_v[(k + 1) % 3];
        const bool a_in = (a.clip.z >= 0.0f && a.clip.w > 1e-6f);
        const bool b_in = (b.clip.z >= 0.0f && b.clip.w > 1e-6f);
        if (a_in) {
          poly[poly_n++] = a;
        }
        if (a_in != b_in) {
          const float denom = a.clip.z - b.clip.z;
          const float t = std::clamp(a.clip.z / (std::abs(denom) > 1e-7f ? denom : 1e-7f), 0.0f, 1.0f);
          ClipVert c{};
          c.clip = {
              a.clip.x + t * (b.clip.x - a.clip.x),
              a.clip.y + t * (b.clip.y - a.clip.y),
              a.clip.z + t * (b.clip.z - a.clip.z),
              a.clip.w + t * (b.clip.w - a.clip.w),
          };
          c.world_pos = lerp(a.world_pos, b.world_pos, t);
          c.world_norm = normalize(lerp(a.world_norm, b.world_norm, t));
          poly[poly_n++] = c;
        }
      }

      if (poly_n == 3) {
        emitTriangle(poly[0], poly[1], poly[2], inst.material);
      } else if (poly_n == 4) {
        emitTriangle(poly[0], poly[1], poly[2], inst.material);
        emitTriangle(poly[0], poly[2], poly[3], inst.material);
      }
    }
  }

  std::vector<std::vector<std::uint32_t>> tile_bins(static_cast<std::size_t>(tiles_x) * tiles_y);
  for (std::uint32_t ti = 0; ti < static_cast<std::uint32_t>(tris.size()); ++ti) {
    const ProjectedTri& t = tris[ti];
    const std::uint32_t tx0 = static_cast<std::uint32_t>(t.min_x) / tile_sz;
    const std::uint32_t tx1 = static_cast<std::uint32_t>(t.max_x) / tile_sz;
    const std::uint32_t ty0 = static_cast<std::uint32_t>(t.min_y) / tile_sz;
    const std::uint32_t ty1 = static_cast<std::uint32_t>(t.max_y) / tile_sz;
    for (std::uint32_t ty = ty0; ty <= ty1; ++ty) {
      for (std::uint32_t tx = tx0; tx <= tx1; ++tx) {
        tile_bins[static_cast<std::size_t>(ty) * tiles_x + tx].push_back(ti);
      }
    }
  }

  // 4. Parallel tile rasterization (each worker owns disjoint screen tiles with local depth buffer)
  const std::uint32_t total_tiles = tiles_x * tiles_y;
  std::uint32_t threads = cfg.num_threads;
  if (threads == 0) {
    threads = std::max(1u, std::thread::hardware_concurrency());
  }
  threads = std::min(threads, std::max(1u, total_tiles));

  std::atomic<std::uint32_t> next_tile{0};
  auto worker = [&]() {
    std::vector<float> tile_depth(static_cast<std::size_t>(tile_sz) * tile_sz, 1.0f);
    while (true) {
      const std::uint32_t tile_idx = next_tile.fetch_add(1u, std::memory_order_relaxed);
      if (tile_idx >= total_tiles) {
        break;
      }
      const std::uint32_t tx = tile_idx % tiles_x;
      const std::uint32_t ty = tile_idx / tiles_x;
      const int x0 = static_cast<int>(tx * tile_sz);
      const int y0 = static_cast<int>(ty * tile_sz);
      const int x1 = std::min(x0 + static_cast<int>(tile_sz), static_cast<int>(cfg.width));
      const int y1 = std::min(y0 + static_cast<int>(tile_sz), static_cast<int>(cfg.height));
      const int tw = x1 - x0;

      std::fill(tile_depth.begin(), tile_depth.end(), 1.0f);

      //Clear tile with studio sky gradient matching Metal fullscreen sky pass
      for (int y = y0; y < y1; ++y) {
        const float screen_v = (static_cast<float>(y) + 0.5f) / fh;
        const float grad = std::pow(std::clamp(1.0f - screen_v, 0.0f, 1.0f), 0.75f);
        const Vec3 sky = linearToSrgb(acesFilmicToneMap(lerp(scene.sky_horizon, scene.sky_zenith, grad)));
        const std::uint8_t r = toByte(sky.x);
        const std::uint8_t g = toByte(sky.y);
        const std::uint8_t b = toByte(sky.z);
        for (int x = x0; x < x1; ++x) {
          const std::size_t off = (static_cast<std::size_t>(y) * cfg.width + static_cast<std::size_t>(x)) * 4u;
          fb.rgba[off + 0] = r;
          fb.rgba[off + 1] = g;
          fb.rgba[off + 2] = b;
          fb.rgba[off + 3] = 255;
        }
      }

      const auto& bin = tile_bins[tile_idx];
      for (const std::uint32_t ti : bin) {
        const ProjectedTri& t = tris[ti];
        const int bx0 = std::max(x0, t.min_x);
        const int bx1 = std::min(x1 - 1, t.max_x);
        const int by0 = std::max(y0, t.min_y);
        const int by1 = std::min(y1 - 1, t.max_y);

        for (int y = by0; y <= by1; ++y) {
          const float py = static_cast<float>(y) + 0.5f;
          for (int x = bx0; x <= bx1; ++x) {
            const float px = static_cast<float>(x) + 0.5f;
            const float w0 = edgeFunction(t.sx[1], t.sy[1], t.sx[2], t.sy[2], px, py);
            const float w1 = edgeFunction(t.sx[2], t.sy[2], t.sx[0], t.sy[0], px, py);
            const float w2 = edgeFunction(t.sx[0], t.sy[0], t.sx[1], t.sy[1], px, py);
            // Front-facing triangles have positive signed area, so interior pixels satisfy w >= 0
            if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) {
              continue;
            }
            const float b0 = w0 * t.inv_area;
            const float b1 = w1 * t.inv_area;
            const float b2 = w2 * t.inv_area;
            const float z = b0 * t.ndc_z[0] + b1 * t.ndc_z[1] + b2 * t.ndc_z[2];
            const std::size_t local_idx = static_cast<std::size_t>((y - y0) * tw + (x - x0));
            if (z < 0.0f || z > 1.0f || z >= tile_depth[local_idx]) {
              continue;
            }
            tile_depth[local_idx] = z;

            // Perspective-correct attribute interpolation
            const float p0 = b0 * t.inv_w[0];
            const float p1 = b1 * t.inv_w[1];
            const float p2 = b2 * t.inv_w[2];
            const float inv_p = 1.0f / std::max(p0 + p1 + p2, 1e-8f);
            const Vec3 world_p = (t.world_pos[0] * p0 + t.world_pos[1] * p1 + t.world_pos[2] * p2) * inv_p;
            const Vec3 world_n = normalize((t.world_norm[0] * p0 + t.world_norm[1] * p1 + t.world_norm[2] * p2) * inv_p);

            float shadow = 1.0f;
            if (cfg.enable_shadows) {
              const float ndotl = std::max(dot(world_n, normalize(-scene.sun.direction)), 0.0f);
              shadow = sampleShadowPcf(shadow_map, cfg.shadow_size, light_vp, world_p, ndotl);
            }

            const Vec3 srgb = evaluatePbrColor(
                world_p, world_n, scene.camera.position, t.material,
                scene.sun, shadow, scene.sky_zenith, scene.sky_horizon, scene.ground_bounce
            );
            const std::size_t off = (static_cast<std::size_t>(y) * cfg.width + static_cast<std::size_t>(x)) * 4u;
            fb.rgba[off + 0] = toByte(srgb.x);
            fb.rgba[off + 1] = toByte(srgb.y);
            fb.rgba[off + 2] = toByte(srgb.z);
            fb.rgba[off + 3] = 255;
          }
        }
      }
    }
  };

  std::vector<std::thread> pool;
  pool.reserve(threads > 1 ? threads - 1 : 0);
  for (std::uint32_t t = 1; t < threads; ++t) {
    pool.emplace_back(worker);
  }
  worker();
  for (auto& th : pool) {
    th.join();
  }

  const auto t_end = Clock::now();
  if (stats != nullptr) {
    stats->total_instances = static_cast<std::uint32_t>(scene.instances().size());
    stats->visible_instances = static_cast<std::uint32_t>(visible.size());
    stats->bvh_nodes_visited = bvh_nodes_visited;
    stats->draw_calls = static_cast<std::uint32_t>(visible.size());
    stats->triangles_submitted = submitted_tris;
    stats->cull_ms = std::chrono::duration<double, std::milli>(t_cull1 - t_cull0).count();
    stats->shadow_ms = std::chrono::duration<double, std::milli>(t_shad1 - t_shad0).count();
    stats->render_ms = std::chrono::duration<double, std::milli>(t_end - t_rend0).count();
    stats->gpu_ms = 0.0;
    stats->total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  }
  return fb;
}

}  // namespace mpbr
