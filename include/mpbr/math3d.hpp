#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace mpbr {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kEps = 1e-6f;

struct Vec2 {
  float x{0.0f};
  float y{0.0f};
};

struct Vec3 {
  float x{0.0f};
  float y{0.0f};
  float z{0.0f};

  constexpr Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  constexpr Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
  constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
  constexpr Vec3 operator*(const Vec3& o) const noexcept { return {x * o.x, y * o.y, z * o.z}; }
  constexpr Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }

  Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
  float operator[](int i) const noexcept { return i == 0 ? x : (i == 1 ? y : z); }
};

inline constexpr Vec3 operator*(float s, const Vec3& v) noexcept { return v * s; }

struct Vec4 {
  float x{0.0f};
  float y{0.0f};
  float z{0.0f};
  float w{1.0f};

  constexpr Vec3 xyz() const noexcept { return {x, y, z}; }
};

inline constexpr float dot(const Vec3& a, const Vec3& b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

inline float length(const Vec3& v) noexcept { return std::sqrt(dot(v, v)); }

inline Vec3 normalize(const Vec3& v) noexcept {
  const float len = length(v);
  return len > kEps ? (v / len) : Vec3{0.0f, 1.0f, 0.0f};
}

inline Vec3 clampVec(const Vec3& v, float lo, float hi) noexcept {
  return {std::clamp(v.x, lo, hi), std::clamp(v.y, lo, hi), std::clamp(v.z, lo, hi)};
}

inline Vec3 lerp(const Vec3& a, const Vec3& b, float t) noexcept {
  return a * (1.0f - t) + b * t;
}

inline Vec3 minVec(const Vec3& a, const Vec3& b) noexcept {
  return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}

inline Vec3 maxVec(const Vec3& a, const Vec3& b) noexcept {
  return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

/**
 * Column-major 4x4 matrix matching Metal/GLSL memory layout (m[col * 4 + row]).
 * Projections map camera clip-space Z into Metal's [0, 1] depth range.
 */
struct Mat4 {
  std::array<float, 16> m{
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
  };

  float& at(int col, int row) noexcept { return m[static_cast<std::size_t>(col * 4 + row)]; }
  float at(int col, int row) const noexcept { return m[static_cast<std::size_t>(col * 4 + row)]; }

  static Mat4 identity() noexcept { return Mat4{}; }

  static Mat4 translate(const Vec3& t) noexcept {
    Mat4 r;
    r.at(3, 0) = t.x;
    r.at(3, 1) = t.y;
    r.at(3, 2) = t.z;
    return r;
  }

  static Mat4 scale(const Vec3& s) noexcept {
    Mat4 r;
    r.at(0, 0) = s.x;
    r.at(1, 1) = s.y;
    r.at(2, 2) = s.z;
    return r;
  }

  static Mat4 rotateY(float rad) noexcept {
    Mat4 r;
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    r.at(0, 0) = c;  r.at(2, 0) = s;
    r.at(0, 2) = -s; r.at(2, 2) = c;
    return r;
  }

  static Mat4 rotateX(float rad) noexcept {
    Mat4 r;
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    r.at(1, 1) = c; r.at(2, 1) = -s;
    r.at(1, 2) = s; r.at(2, 2) = c;
    return r;
  }

  static Mat4 lookAt(const Vec3& eye, const Vec3& target, const Vec3& up) noexcept {
    const Vec3 f = normalize(target - eye);
    const Vec3 s = normalize(cross(f, up));
    const Vec3 u = cross(s, f);
    Mat4 r;
    r.at(0, 0) = s.x;  r.at(1, 0) = s.y;  r.at(2, 0) = s.z;  r.at(3, 0) = -dot(s, eye);
    r.at(0, 1) = u.x;  r.at(1, 1) = u.y;  r.at(2, 1) = u.z;  r.at(3, 1) = -dot(u, eye);
    r.at(0, 2) = -f.x; r.at(1, 2) = -f.y; r.at(2, 2) = -f.z; r.at(3, 2) = dot(f, eye);
    r.at(3, 3) = 1.0f;
    return r;
  }

  //Right-handed perspective mapping z in [-near, -far] to Metal NDC [0, 1]
  static Mat4 perspectiveMetal(float fov_y_rad, float aspect, float near_z, float far_z) noexcept {
    const float f = 1.0f / std::tan(fov_y_rad * 0.5f);
    Mat4 r;
    r.m.fill(0.0f);
    r.at(0, 0) = f / aspect;
    r.at(1, 1) = f;
    r.at(2, 2) = far_z / (near_z - far_z);
    r.at(2, 3) = -1.0f;
    r.at(3, 2) = (near_z * far_z) / (near_z - far_z);
    return r;
  }

  //Right-handed orthographic projection mapping z into Metal NDC [0, 1]
  static Mat4 orthoMetal(float l, float r_val, float b, float t, float near_z, float far_z) noexcept {
    Mat4 out;
    out.m.fill(0.0f);
    out.at(0, 0) = 2.0f / (r_val - l);
    out.at(1, 1) = 2.0f / (t - b);
    out.at(2, 2) = 1.0f / (near_z - far_z);
    out.at(3, 0) = -(r_val + l) / (r_val - l);
    out.at(3, 1) = -(t + b) / (t - b);
    out.at(3, 2) = near_z / (near_z - far_z);
    out.at(3, 3) = 1.0f;
    return out;
  }

  Mat4 operator*(const Mat4& rhs) const noexcept {
    Mat4 out;
    out.m.fill(0.0f);
    for (int col = 0; col < 4; ++col) {
      for (int row = 0; row < 4; ++row) {
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
          sum += at(k, row) * rhs.at(col, k);
        }
        out.at(col, row) = sum;
      }
    }
    return out;
  }

  Vec4 mulVec4(const Vec4& v) const noexcept {
    return {
        at(0, 0) * v.x + at(1, 0) * v.y + at(2, 0) * v.z + at(3, 0) * v.w,
        at(0, 1) * v.x + at(1, 1) * v.y + at(2, 1) * v.z + at(3, 1) * v.w,
        at(0, 2) * v.x + at(1, 2) * v.y + at(2, 2) * v.z + at(3, 2) * v.w,
        at(0, 3) * v.x + at(1, 3) * v.y + at(2, 3) * v.z + at(3, 3) * v.w,
    };
  }

  Vec3 mulPoint(const Vec3& p) const noexcept {
    return mulVec4({p.x, p.y, p.z, 1.0f}).xyz();
  }

  Vec3 mulDir(const Vec3& d) const noexcept {
    return mulVec4({d.x, d.y, d.z, 0.0f}).xyz();
  }

  // Inverse-transpose of upper-left 3x3 for non-uniform scale normal transformation
  Mat4 normalMatrix() const noexcept {
    const float a00 = at(0, 0), a01 = at(1, 0), a02 = at(2, 0);
    const float a10 = at(0, 1), a11 = at(1, 1), a12 = at(2, 1);
    const float a20 = at(0, 2), a21 = at(1, 2), a22 = at(2, 2);

    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = -(a10 * a22 - a12 * a20);
    const float c02 = a10 * a21 - a11 * a20;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::abs(det) < 1e-8f) {
      return Mat4::identity();
    }
    const float inv_det = 1.0f / det;
    Mat4 out;
    out.at(0, 0) = c00 * inv_det;
    out.at(1, 0) = c01 * inv_det;
    out.at(2, 0) = c02 * inv_det;
    out.at(0, 1) = -(a01 * a22 - a02 * a21) * inv_det;
    out.at(1, 1) = (a00 * a22 - a02 * a20) * inv_det;
    out.at(2, 1) = -(a00 * a21 - a01 * a20) * inv_det;
    out.at(0, 2) = (a01 * a12 - a02 * a11) * inv_det;
    out.at(1, 2) = -(a00 * a12 - a02 * a10) * inv_det;
    out.at(2, 2) = (a00 * a11 - a01 * a10) * inv_det;
    return out;
  }
};

struct Quat {
  float x{0.0f};
  float y{0.0f};
  float z{0.0f};
  float w{1.0f};

  static Quat fromAxisAngle(const Vec3& axis, float rad) noexcept {
    const Vec3 a = normalize(axis);
    const float half = rad * 0.5f;
    const float s = std::sin(half);
    return {a.x * s, a.y * s, a.z * s, std::cos(half)};
  }

  Quat normalized() const noexcept {
    const float len = std::sqrt(x * x + y * y + z * z + w * w);
    return len > kEps ? Quat{x / len, y / len, z / len, w / len} : Quat{};
  }

  Vec3 rotate(const Vec3& v) const noexcept {
    const Vec3 qv{x, y, z};
    const Vec3 t = 2.0f * cross(qv, v);
    return v + w * t + cross(qv, t);
  }

  Mat4 toMat4() const noexcept {
    const Quat q = normalized();
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    Mat4 r;
    r.at(0, 0) = 1.0f - 2.0f * (yy + zz);
    r.at(0, 1) = 2.0f * (xy + wz);
    r.at(0, 2) = 2.0f * (xz - wy);
    r.at(1, 0) = 2.0f * (xy - wz);
    r.at(1, 1) = 1.0f - 2.0f * (xx + zz);
    r.at(1, 2) = 2.0f * (yz + wx);
    r.at(2, 0) = 2.0f * (xz + wy);
    r.at(2, 1) = 2.0f * (yz - wx);
    r.at(2, 2) = 1.0f - 2.0f * (xx + yy);
    return r;
  }

  static Quat slerp(const Quat& a, const Quat& b, float t) noexcept {
    float cos_theta = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    Quat end = b;
    if (cos_theta < 0.0f) {
      cos_theta = -cos_theta;
      end = {-b.x, -b.y, -b.z, -b.w};
    }
    if (cos_theta > 0.9995f) {
      return Quat{
          a.x + t * (end.x - a.x),
          a.y + t * (end.y - a.y),
          a.z + t * (end.z - a.z),
          a.w + t * (end.w - a.w),
      }.normalized();
    }
    const float theta = std::acos(std::clamp(cos_theta, -1.0f, 1.0f));
    const float sin_t = std::sin(theta);
    const float w0 = std::sin((1.0f - t) * theta) / sin_t;
    const float w1 = std::sin(t * theta) / sin_t;
    return {
        w0 * a.x + w1 * end.x,
        w0 * a.y + w1 * end.y,
        w0 * a.z + w1 * end.z,
        w0 * a.w + w1 * end.w,
    };
  }
};

struct Ray {
  Vec3 origin{};
  Vec3 dir{0.0f, 0.0f, -1.0f};
};

struct Aabb {
  Vec3 min{std::numeric_limits<float>::infinity(),
           std::numeric_limits<float>::infinity(),
           std::numeric_limits<float>::infinity()};
  Vec3 max{-std::numeric_limits<float>::infinity(),
           -std::numeric_limits<float>::infinity(),
           -std::numeric_limits<float>::infinity()};

  void expand(const Vec3& p) noexcept {
    min = minVec(min, p);
    max = maxVec(max, p);
  }

  void expand(const Aabb& b) noexcept {
    min = minVec(min, b.min);
    max = maxVec(max, b.max);
  }

  Vec3 centroid() const noexcept { return (min + max) * 0.5f; }
  Vec3 extent() const noexcept { return max - min; }

  float surfaceArea() const noexcept {
    const Vec3 e = extent();
    if (e.x < 0.0f || e.y < 0.0f || e.z < 0.0f) {
      return 0.0f;
    }
    return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
  }

  Aabb transformed(const Mat4& mat) const noexcept {
    Aabb out;
    for (int i = 0; i < 8; ++i) {
      const Vec3 corner{
          (i & 1) ? max.x : min.x,
          (i & 2) ? max.y : min.y,
          (i & 4) ? max.z : min.z,
      };
      out.expand(mat.mulPoint(corner));
    }
    return out;
  }

  //Slab test returning true if ray intersects [t_min, t_max]
  bool intersect(const Ray& ray, float t_min, float t_max, float& out_t) const noexcept {
    float lo = t_min;
    float hi = t_max;
    for (int axis = 0; axis < 3; ++axis) {
      const float d = ray.dir[axis];
      const float o = ray.origin[axis];
      if (std::abs(d) < 1e-8f) {
        if (o < min[axis] || o > max[axis]) {
          return false;
        }
        continue;
      }
      const float inv_d = 1.0f / d;
      float t0 = (min[axis] - o) * inv_d;
      float t1 = (max[axis] - o) * inv_d;
      if (t0 > t1) {
        std::swap(t0, t1);
      }
      lo = std::max(lo, t0);
      hi = std::min(hi, t1);
      if (hi < lo) {
        return false;
      }
    }
    out_t = lo;
    return true;
  }
};

struct Plane {
  Vec3 normal{0.0f, 1.0f, 0.0f};
  float d{0.0f};

  void normalize() noexcept {
    const float len = length(normal);
    if (len > kEps) {
      normal = normal / len;
      d /= len;
    }
  }
};

/**
 * 6-plane camera view frustum extracted via Gribb-Hartmann from a Metal [0, 1]
 * depth view-projection matrix.
 */
struct Frustum {
  std::array<Plane, 6> planes{};

  static Frustum fromMetalViewProj(const Mat4& vp) noexcept {
    auto row = [&](int r) -> Vec4 {
      return {vp.at(0, r), vp.at(1, r), vp.at(2, r), vp.at(3, r)};
    };
    const Vec4 r0 = row(0);
    const Vec4 r1 = row(1);
    const Vec4 r2 = row(2);
    const Vec4 r3 = row(3);

    Frustum f;
    // Left, Right, Bottom, Top, Near (z >= 0 for Metal), Far (z <= w)
    f.planes[0] = {{r3.x + r0.x, r3.y + r0.y, r3.z + r0.z}, r3.w + r0.w};
    f.planes[1] = {{r3.x - r0.x, r3.y - r0.y, r3.z - r0.z}, r3.w - r0.w};
    f.planes[2] = {{r3.x + r1.x, r3.y + r1.y, r3.z + r1.z}, r3.w + r1.w};
    f.planes[3] = {{r3.x - r1.x, r3.y - r1.y, r3.z - r1.z}, r3.w - r1.w};
    f.planes[4] = {{r2.x, r2.y, r2.z}, r2.w};
    f.planes[5] = {{r3.x - r2.x, r3.y - r2.y, r3.z - r2.z}, r3.w - r2.w};
    for (auto& p : f.planes) {
      p.normalize();
    }
    return f;
  }

  // Positive-vertex AABB test: rejects any box completely outside a single frustum plane
  bool intersects(const Aabb& box) const noexcept {
    for (const auto& pl : planes) {
      const Vec3 p_vertex{
          pl.normal.x >= 0.0f ? box.max.x : box.min.x,
          pl.normal.y >= 0.0f ? box.max.y : box.min.y,
          pl.normal.z >= 0.0f ? box.max.z : box.min.z,
      };
      if (dot(pl.normal, p_vertex) + pl.d < 0.0f) {
        return false;
      }
    }
    return true;
  }
};

}  // namespace mpbr
