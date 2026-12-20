#include "mpbr/scene.hpp"

#include <cmath>
#include <random>

namespace mpbr {

std::uint32_t Scene::addMesh(Mesh mesh) {
  mesh.recomputeBounds();
  const auto id = static_cast<std::uint32_t>(meshes_.size());
  meshes_.push_back(std::move(mesh));
  return id;
}

void Scene::addInstance(std::uint32_t mesh_id, const Mat4& model, const Material& mat) {
  RenderInstance inst{};
  inst.mesh_id = mesh_id;
  inst.model = model;
  inst.normal_matrix = model.normalMatrix();
  inst.material = mat;
  inst.world_bounds = meshes_[mesh_id].local_bounds.transformed(model);
  instances_.push_back(inst);
}

void Scene::buildBvh() {
  std::vector<Aabb> bounds;
  bounds.reserve(instances_.size());
  for (const auto& inst : instances_) {
    bounds.push_back(inst.world_bounds);
  }
  bvh_.build(bounds);
}

Scene Scene::makePbrShowcase() {
  Scene scene;
  scene.camera.position = {0.0f, 4.4f, 11.4f};
  scene.camera.target = {0.0f, 1.35f, -0.4f};
  scene.camera.fov_y_deg = 42.0f;
  scene.camera.near_z = 0.1f;
  scene.camera.far_z = 120.0f;

  scene.sun.direction = normalize({-0.55f, -0.76f, -0.34f});
  scene.sun.color = {1.0f, 0.95f, 0.88f};
  scene.sun.intensity = 3.9f;
  scene.sun.shadow_ortho_extent = 11.5f;

  const std::uint32_t ground_mesh = scene.addMesh(makeGroundPlane(14.0f, 10));
  const std::uint32_t sphere_mesh = scene.addMesh(makeUvSphere(0.55f, 28, 42));
  const std::uint32_t box_mesh = scene.addMesh(makeBox({0.5f, 0.5f, 0.5f}));
  const std::uint32_t torus_mesh = scene.addMesh(makeTorus(0.95f, 0.28f, 48, 24));

  //Matte architectural floor tiles
  scene.addInstance(
      ground_mesh,
      Mat4::identity(),
      Material{{0.42f, 0.44f, 0.47f}, 0.05f, 0.82f, 1.0f}
  );

  // Classic 5x3 PBR material matrix: roughness sweeps across X, metallic across rows
  const Vec3 row_albedos[3] = {
      {0.84f, 0.20f, 0.16f},  // dielectric ceramic red
      {0.95f, 0.76f, 0.34f},  // brushed-to-polished gold
      {0.78f, 0.83f, 0.89f},  // titanium / steel
  };
  const float row_metallic[3] = {0.05f, 0.92f, 1.0f};
  const float row_y[3] = {0.62f, 2.05f, 3.48f};
  const float row_z[3] = {1.35f, -0.15f, -1.65f};

  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 5; ++col) {
      const float x = (static_cast<float>(col) - 2.0f) * 1.55f;
      const float roughness= 0.10f + 0.20f * static_cast<float>(col);
      const Mat4 model = Mat4::translate({x, row_y[row], row_z[row]});
      scene.addInstance(
          sphere_mesh,
          model,
          Material{row_albedos[row], row_metallic[row], roughness, 1.0f}
      );
    }
  }

  // Hero copper torus tilted to catch specular highlights and cast a ring shadow
  const Mat4 torus_model = Mat4::translate({-4.6f, 1.45f, 1.15f})
      * Mat4::rotateY(0.55f)
      * Mat4::rotateX(0.45f);
  scene.addInstance(
      torus_mesh,
      torus_model,
      Material{{0.94f, 0.56f, 0.38f}, 0.96f, 0.24f, 1.0f}
  );

  // Pedestal block under the hero torus
  scene.addInstance(
      box_mesh,
      Mat4::translate({-4.6f, 0.22f, 1.15f}) * Mat4::scale({2.4f, 0.44f, 2.4f}),
      Material{{0.24f, 0.26f, 0.30f}, 0.15f, 0.65f, 1.0f}
  );

  // Architectural columns on the right casting long directional soft shadows
  const Vec3 pillar_albedos[3] = {
      {0.22f, 0.52f, 0.78f},
      {0.26f, 0.66f, 0.54f},
      {0.88f, 0.86f, 0.82f},
  };
  for (int i = 0; i < 3; ++i) {
    const float fi = static_cast<float>(i);
    const float h = 1.6f + fi * 0.85f;
    const Mat4 m = Mat4::translate({4.5f + fi * 0.45f, h * 0.5f, 1.8f - fi * 1.95f})
        * Mat4::rotateY(0.25f * fi)
        * Mat4::scale({0.78f, h, 0.78f});
    scene.addInstance(
        box_mesh,
        m,
        Material{pillar_albedos[i], (i == 2) ? 0.10f : 0.45f, 0.32f + 0.14f * fi, 1.0f}
    );
  }

  // Low foreground accent prism
  scene.addInstance(
      box_mesh,
      Mat4::translate({0.0f, 0.26f, 3.65f}) * Mat4::rotateY(0.32f) * Mat4::scale({3.6f, 0.52f, 0.75f}),
      Material{{0.18f, 0.22f, 0.28f}, 0.65f, 0.30f, 1.0f}
  );

  scene.buildBvh();
  return scene;
}

Scene Scene::makeStressScene(std::uint32_t instance_count) {
  Scene scene;
  scene.camera.position = {0.0f, 9.5f, 24.0f};
  scene.camera.target = {0.0f, 1.5f, 0.0f};
  scene.camera.fov_y_deg = 48.0f;
  scene.camera.near_z = 0.2f;
  scene.camera.far_z = 110.0f;

  scene.sun.direction = normalize({-0.45f, -0.82f, -0.35f});
  scene.sun.shadow_ortho_extent = 34.0f;

  const std::uint32_t ground_mesh = scene.addMesh(makeGroundPlane(95.0f, 8));
  const std::uint32_t sphere_mesh = scene.addMesh(makeUvSphere(0.45f, 14, 20));
  const std::uint32_t box_mesh = scene.addMesh(makeBox({0.42f, 0.42f, 0.42f}));
  const std::uint32_t torus_mesh = scene.addMesh(makeTorus(0.55f, 0.18f, 20, 12));

  scene.addInstance(
      ground_mesh,
      Mat4::identity(),
      Material{{0.36f, 0.39f, 0.43f}, 0.05f, 0.85f, 1.0f}
  );

  //Deterministic PRNG distributes instances across a 180x180 world so camera sees ~20-35%
  std::mt19937 rng(20270518u);
  std::uniform_real_distribution<float> pos_dist(-90.0f, 90.0f);
  std::uniform_real_distribution<float> y_dist(0.5f, 4.5f);
  std::uniform_real_distribution<float> scale_dist(0.55f, 1.55f);
  std::uniform_real_distribution<float> rot_dist(0.0f, 2.0f * kPi);
  std::uniform_real_distribution<float> unit_dist(0.0f, 1.0f);

  const std::uint32_t mesh_ids[3] = {sphere_mesh, box_mesh, torus_mesh};
  for (std::uint32_t i = 0; i < instance_count; ++i) {
    const float px = pos_dist(rng);
    const float py = y_dist(rng);
    const float pz = pos_dist(rng);
    const float s = scale_dist(rng);
    const Mat4 model = Mat4::translate({px, py, pz})
        * Mat4::rotateY(rot_dist(rng))
        * Mat4::scale({s, s, s});
    const Material mat{
        {0.25f + 0.70f * unit_dist(rng),
         0.25f + 0.70f * unit_dist(rng),
         0.25f + 0.70f * unit_dist(rng)},
        unit_dist(rng) > 0.5f ? 0.90f : 0.08f,
        0.15f + 0.75f * unit_dist(rng),
        1.0f,
    };
    scene.addInstance(mesh_ids[i % 3], model, mat);
  }

  scene.buildBvh();
  return scene;
}

}  // namespace mpbr
