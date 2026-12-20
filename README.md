# MetalPBR

Zero-dependency C++20 and Apple Metal 3D Physically Based Renderer (PBR) with a matching multi-threaded CPU reference software rasterizer, binned Surface Area Heuristic (SAH) BVH frustum culling, hardware instancing, directional PCF soft shadows, and ACES filmic tone mapping.

![PBR Showcase Render](renders/showcase.png)

## Architecture

- **3D Math & Projection (`include/mpbr/math3d.hpp`)**: Column-major `Mat4` with right-handed Apple Metal `[0, 1]` perspective/orthographic projections, inverse-transpose normal matrices for non-uniform scale, quaternion `slerp`, slab ray-AABB intersection, and Gribb-Hartmann 6-plane frustum extraction.
- **Binned SAH BVH (`include/mpbr/bvh.hpp`, `src/bvh.cpp`)**: 8-bin Surface Area Heuristic tree over world-space instance AABBs supporting hierarchical frustum culling (exact parity verified against brute force) and closest-hit ray traversal.
- **Native Apple Metal GPU Pipeline (`shaders/pbr_shadows.metal`, `src/metal_renderer.mm`)**:
  - Runtime MSL shader compilation via `newLibraryWithSource:options:error:`.
  - Pass 1: `2048x2048` `Depth32Float` directional shadow map pass using hardware instancing.
  - Pass 2: Fullscreen studio sky pass + instanced Cook-Torrance GGX PBR (`GGX NDF`, `Smith Schlick-GGX`, `Schlick Fresnel`, hemisphere environment reflection, `3x3` PCF shadow sampling with slope-scaled bias, ACES filmic tone mapping, sRGB output).
  - Visible instances are grouped by mesh into `drawIndexedPrimitives:... instanceCount:` batches, collapsing thousands of objects into one draw call per unique mesh.
- **Multi-Threaded Tile-Based CPU Reference Rasterizer (`src/cpu_rasterizer.cpp`)**:
  - 32x32 screen-space triangle binning with lock-free atomic tile dispatch across CPU threads and per-tile local depth buffers.
  - Sutherland-Hodgman near-plane clipping (`clip.z >= 0`), perspective-correct attribute interpolation, and shared PBR/shadow math for cross-backend golden-image verification.
- **Lossless PNG Writer & Golden Parity (`src/png_writer.cpp`)**: Built-in `zlib` PNG encoder and RGB PSNR comparator (`58.12 dB` between Apple M3 Metal GPU and CPU reference rasterizer on the 1280x720 showcase).

![4000-Instance Stress Render](renders/stress_4000.png)

## Measured Benchmarks (Apple M3, 1280x720, 2048x2048 Shadows)

| Scene | Instances (Visible / Total) | BVH Cull Time | Draw Calls (Metal vs. Uninstanced) | Metal GPU Time (FPS) | CPU Tile Rasterizer | Metal Speedup | Metal vs. CPU PSNR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `showcase` (37,844 tris) | 22 / 22 (0.0% culled) | 0.002 ms | 4 vs. 22 | **0.769 ms (1,301 FPS)** | 44.08 ms | **57.3x** | **58.12 dB** |
| `stress` (453,124 visible tris) | 1,284 / 4,001 (**67.9% culled**) | **0.045 ms** | **4** vs. 1,284 (321x fewer) | **1.247 ms (802 FPS)** | 94.43 ms | **75.7x** | 27.64 dB |

## Build & Run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Render showcase with both Apple Metal GPU and CPU reference + PSNR parity check
./build/metal_pbr --backend both --scene showcase --width 1280 --height 720 --out renders/showcase.png

# Run 4,000-instance SAH BVH culling & GPU instancing stress benchmark
./build/metal_pbr --backend metal --scene stress --instances 4000 --width 1280 --height 720 --out renders/stress_4000.png
```

On Linux (CI), the Apple Metal backend cleanly falls back to the stub and compiles/verifies the full C++20 math, SAH BVH, PBR shading, PNG encoder, and multi-threaded CPU rasterizer test suite.

## Test Coverage

`mpbr_tests` runs **14 GoogleTest suites/cases** covering Metal `[0, 1]` perspective & orthographic projections, non-uniform scale normal matrices, quaternion `slerp`, frustum plane rejection, procedural mesh validity, exact SAH BVH vs. brute-force frustum parity, closest-hit BVH raycasting, PBR energy/shadow response, CPU shadow-map darkening, PNG signature/PSNR validation, stress-scene culling ratios, and live Metal shader compilation + GPU-vs-CPU golden-frame PSNR parity.
