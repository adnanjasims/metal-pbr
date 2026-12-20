#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mpbr/metal_renderer.hpp"

#include <chrono>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace mpbr {

namespace {

struct alignas(16) GpuVertex {
  float px, py, pz;
  float nx, ny, nz;
  float u, v;
};

struct alignas(16) GpuFrameUniforms {
  float view_proj[16];
  float light_view_proj[16];
  float camera_pos[4];
  float light_dir_intensity[4];
  float light_color_shadow[4];
  float sky_zenith[4];
  float sky_horizon[4];
  float ground_bounce[4];
};

struct alignas(16) GpuInstanceData {
  float model[16];
  float normal_matrix[16];
  float albedo_metallic[4];
  float roughness_ao[4];
};

struct GpuMeshBuffers {
  id<MTLBuffer> vertex_buffer = nil;
  id<MTLBuffer> index_buffer = nil;
  NSUInteger index_count = 0;
};

std::string loadShaderSource(std::string& out_error) {
  const std::vector<std::string> candidates = {
      std::string(MPBR_SHADER_DIR) + "/pbr_shadows.metal",
      "shaders/pbr_shadows.metal",
      "../shaders/pbr_shadows.metal",
  };
  for (const auto& path : candidates) {
    std::ifstream ifs(path);
    if (ifs) {
      std::ostringstream ss;
      ss << ifs.rdbuf();
      return ss.str();
    }
  }
  out_error = "Could not locate shaders/pbr_shadows.metal";
  return {};
}

}  // namespace

struct MetalPbrRenderer::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLRenderPipelineState> sky_pso = nil;
  id<MTLRenderPipelineState> shadow_pso = nil;
  id<MTLRenderPipelineState> pbr_pso = nil;
  id<MTLDepthStencilState> depth_state = nil;
  id<MTLDepthStencilState> sky_depth_state = nil;
  std::string device_name{"Unavailable"};
  std::string last_error;
  bool available = false;

  Impl() {
    @autoreleasepool {
      device = MTLCreateSystemDefaultDevice();
      if (device == nil) {
        last_error = "MTLCreateSystemDefaultDevice returned nil (no Metal GPU accessible in current environment)";
        return;
      }
      device_name = std::string([[device name] UTF8String]);
      queue = [device newCommandQueue];
      if (queue == nil) {
        last_error = "Failed to create Metal command queue";
        return;
      }

      std::string src = loadShaderSource(last_error);
      if (src.empty()) {
        return;
      }
      NSString* ns_src = [NSString stringWithUTF8String:src.c_str()];
      NSError* err = nil;
      MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
      library = [device newLibraryWithSource:ns_src options:opts error:&err];
      if (library == nil) {
        last_error = err ? std::string([[err localizedDescription] UTF8String])
                         : "Failed to compile MSL shader library";
        return;
      }

      MTLVertexDescriptor* vdesc = [[MTLVertexDescriptor alloc] init];
      vdesc.attributes[0].format = MTLVertexFormatFloat3;
      vdesc.attributes[0].offset = offsetof(GpuVertex, px);
      vdesc.attributes[0].bufferIndex = 0;

      vdesc.attributes[1].format = MTLVertexFormatFloat3;
      vdesc.attributes[1].offset = offsetof(GpuVertex, nx);
      vdesc.attributes[1].bufferIndex = 0;

      vdesc.attributes[2].format = MTLVertexFormatFloat2;
      vdesc.attributes[2].offset = offsetof(GpuVertex, u);
      vdesc.attributes[2].bufferIndex = 0;

      vdesc.layouts[0].stride = sizeof(GpuVertex);
      vdesc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;

      //Sky background pipeline
      {
        MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
        pd.vertexFunction = [library newFunctionWithName:@"sky_vertex"];
        pd.fragmentFunction = [library newFunctionWithName:@"sky_fragment"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        sky_pso = [device newRenderPipelineStateWithDescriptor:pd error:&err];
        if (sky_pso == nil) {
          last_error = err ? std::string([[err localizedDescription] UTF8String]) : "sky_pso failed";
          return;
        }
      }

      //Shadow depth-only pipeline
      {
        MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
        pd.vertexFunction = [library newFunctionWithName:@"shadow_vertex"];
        pd.fragmentFunction = nil;
        pd.vertexDescriptor = vdesc;
        pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        shadow_pso = [device newRenderPipelineStateWithDescriptor:pd error:&err];
        if (shadow_pso == nil) {
          last_error = err ? std::string([[err localizedDescription] UTF8String]) : "shadow_pso failed";
          return;
        }
      }

      //Instanced PBR color pipeline
      {
        MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
        pd.vertexFunction = [library newFunctionWithName:@"pbr_vertex"];
        pd.fragmentFunction = [library newFunctionWithName:@"pbr_fragment"];
        pd.vertexDescriptor = vdesc;
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        pbr_pso = [device newRenderPipelineStateWithDescriptor:pd error:&err];
        if (pbr_pso == nil) {
          last_error = err ? std::string([[err localizedDescription] UTF8String]) : "pbr_pso failed";
          return;
        }
      }

      MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
      dsd.depthCompareFunction = MTLCompareFunctionLess;
      dsd.depthWriteEnabled = YES;
      depth_state = [device newDepthStencilStateWithDescriptor:dsd];

      MTLDepthStencilDescriptor* sdsd = [[MTLDepthStencilDescriptor alloc] init];
      sdsd.depthCompareFunction = MTLCompareFunctionAlways;
      sdsd.depthWriteEnabled = NO;
      sky_depth_state = [device newDepthStencilStateWithDescriptor:sdsd];

      available = true;
    }
  }
};

MetalPbrRenderer::MetalPbrRenderer() : impl_(new Impl()) {}
MetalPbrRenderer::~MetalPbrRenderer() { delete impl_; }

bool MetalPbrRenderer::isAvailable() const noexcept { return impl_->available; }
std::string MetalPbrRenderer::deviceName() const { return impl_->device_name; }
std::string MetalPbrRenderer::lastError() const { return impl_->last_error; }

Framebuffer MetalPbrRenderer::render(const Scene& scene, const MetalRenderConfig& cfg,
                                     RenderStats* stats) {
  Framebuffer fb;
  if (!impl_->available) {
    return fb;
  }

  using Clock = std::chrono::steady_clock;
  const auto t_start = Clock::now();

  @autoreleasepool {
    const float aspect = static_cast<float>(cfg.width) / static_cast<float>(cfg.height);
    const Mat4 vp = scene.camera.viewProjMatrix(aspect);
    const Mat4 light_vp = scene.sun.lightViewProj();

    // 1. Hierarchical SAH BVH frustum culling on CPU
    const auto t_cull0 = Clock::now();
    const Frustum frustum = Frustum::fromMetalViewProj(vp);
    std::uint32_t bvh_nodes = 0;
    const std::vector<std::uint32_t> visible = scene.bvh().cullFrustum(frustum, &bvh_nodes);
    const auto t_cull1 = Clock::now();

    // 2. Upload shared meshes once to GPU buffers
    std::vector<GpuMeshBuffers> gpu_meshes(scene.meshes().size());
    for (std::size_t mi = 0; mi < scene.meshes().size(); ++mi) {
      const Mesh& m = scene.meshes()[mi];
      std::vector<GpuVertex> verts;
      verts.reserve(m.vertices.size());
      for (const auto& v : m.vertices) {
        verts.push_back(GpuVertex{
            v.position.x, v.position.y, v.position.z,
            v.normal.x, v.normal.y, v.normal.z,
            v.uv.x, v.uv.y,
        });
      }
      gpu_meshes[mi].vertex_buffer = [impl_->device newBufferWithBytes:verts.data()
                                                                length:verts.size() * sizeof(GpuVertex)
                                                               options:MTLResourceStorageModeShared];
      gpu_meshes[mi].index_buffer = [impl_->device newBufferWithBytes:m.indices.data()
                                                               length:m.indices.size() * sizeof(std::uint32_t)
                                                              options:MTLResourceStorageModeShared];
      gpu_meshes[mi].index_count = m.indices.size();
    }

    auto packInstance = [](const RenderInstance& inst) -> GpuInstanceData {
      GpuInstanceData g{};
      std::memcpy(g.model, inst.model.m.data(), sizeof(g.model));
      std::memcpy(g.normal_matrix, inst.normal_matrix.m.data(), sizeof(g.normal_matrix));
      g.albedo_metallic[0] = inst.material.albedo.x;
      g.albedo_metallic[1] = inst.material.albedo.y;
      g.albedo_metallic[2] = inst.material.albedo.z;
      g.albedo_metallic[3] = inst.material.metallic;
      g.roughness_ao[0] = inst.material.roughness;
      g.roughness_ao[1] = inst.material.ao;
      return g;
    };

    // 3. Group visible instances by mesh_id to collapse draw calls via hardware instancing
    struct InstancedBatch {
      std::uint32_t mesh_id{0};
      std::uint32_t base_offset{0};
      std::uint32_t count{0};
    };

    std::vector<std::vector<std::uint32_t>> by_mesh(scene.meshes().size());
    for (const std::uint32_t idx : visible) {
      by_mesh[scene.instances()[idx].mesh_id].push_back(idx);
    }

    std::vector<GpuInstanceData> vis_gpu_instances;
    vis_gpu_instances.reserve(visible.size());
    std::vector<InstancedBatch> vis_batches;
    std::uint64_t submitted_tris = 0;

    for (std::uint32_t mi = 0; mi < static_cast<std::uint32_t>(by_mesh.size()); ++mi) {
      if (by_mesh[mi].empty()) {
        continue;
      }
      InstancedBatch batch{};
      batch.mesh_id = mi;
      batch.base_offset = static_cast<std::uint32_t>(vis_gpu_instances.size());
      batch.count = static_cast<std::uint32_t>(by_mesh[mi].size());
      for (const std::uint32_t idx : by_mesh[mi]) {
        vis_gpu_instances.push_back(packInstance(scene.instances()[idx]));
      }
      submitted_tris += (scene.meshes()[mi].indices.size() / 3u) * batch.count;
      vis_batches.push_back(batch);
    }

    // Shadow casters include all scene instances grouped by mesh for instanced shadow pass
    std::vector<std::vector<std::uint32_t>> shadow_by_mesh(scene.meshes().size());
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(scene.instances().size()); ++i) {
      shadow_by_mesh[scene.instances()[i].mesh_id].push_back(i);
    }
    std::vector<GpuInstanceData> shadow_gpu_instances;
    shadow_gpu_instances.reserve(scene.instances().size());
    std::vector<InstancedBatch> shadow_batches;
    for (std::uint32_t mi = 0; mi < static_cast<std::uint32_t>(shadow_by_mesh.size()); ++mi) {
      if (shadow_by_mesh[mi].empty()) {
        continue;
      }
      InstancedBatch batch{};
      batch.mesh_id = mi;
      batch.base_offset = static_cast<std::uint32_t>(shadow_gpu_instances.size());
      batch.count = static_cast<std::uint32_t>(shadow_by_mesh[mi].size());
      for (const std::uint32_t idx : shadow_by_mesh[mi]) {
        shadow_gpu_instances.push_back(packInstance(scene.instances()[idx]));
      }
      shadow_batches.push_back(batch);
    }

    id<MTLBuffer> vis_inst_buf = vis_gpu_instances.empty()
        ? nil
        : [impl_->device newBufferWithBytes:vis_gpu_instances.data()
                                     length:vis_gpu_instances.size() * sizeof(GpuInstanceData)
                                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> shad_inst_buf = shadow_gpu_instances.empty()
        ? nil
        : [impl_->device newBufferWithBytes:shadow_gpu_instances.data()
                                     length:shadow_gpu_instances.size() * sizeof(GpuInstanceData)
                                    options:MTLResourceStorageModeShared];

    // 4. Create offscreen color, depth, and directional shadow textures
    MTLTextureDescriptor* color_td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:cfg.width
                                                          height:cfg.height
                                                       mipmapped:NO];
    color_td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    color_td.storageMode = MTLStorageModeShared;
    id<MTLTexture> color_tex = [impl_->device newTextureWithDescriptor:color_td];

    MTLTextureDescriptor* depth_td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                           width:cfg.width
                                                          height:cfg.height
                                                       mipmapped:NO];
    depth_td.usage = MTLTextureUsageRenderTarget;
    depth_td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> depth_tex = [impl_->device newTextureWithDescriptor:depth_td];

    MTLTextureDescriptor* shadow_td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                           width:cfg.shadow_size
                                                          height:cfg.shadow_size
                                                       mipmapped:NO];
    shadow_td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    shadow_td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> shadow_tex = [impl_->device newTextureWithDescriptor:shadow_td];

    GpuFrameUniforms uniforms{};
    std::memcpy(uniforms.view_proj, vp.m.data(), sizeof(uniforms.view_proj));
    std::memcpy(uniforms.light_view_proj, light_vp.m.data(), sizeof(uniforms.light_view_proj));
    uniforms.camera_pos[0] = scene.camera.position.x;
    uniforms.camera_pos[1] = scene.camera.position.y;
    uniforms.camera_pos[2] = scene.camera.position.z;
    uniforms.camera_pos[3] = 1.0f;

    const Vec3 ldir = normalize(scene.sun.direction);
    uniforms.light_dir_intensity[0] = ldir.x;
    uniforms.light_dir_intensity[1] = ldir.y;
    uniforms.light_dir_intensity[2] = ldir.z;
    uniforms.light_dir_intensity[3] = scene.sun.intensity;

    uniforms.light_color_shadow[0] = scene.sun.color.x;
    uniforms.light_color_shadow[1] = scene.sun.color.y;
    uniforms.light_color_shadow[2] = scene.sun.color.z;
    uniforms.light_color_shadow[3] = cfg.enable_shadows ? 1.0f : 0.0f;

    uniforms.sky_zenith[0] = scene.sky_zenith.x;
    uniforms.sky_zenith[1] = scene.sky_zenith.y;
    uniforms.sky_zenith[2] = scene.sky_zenith.z;
    uniforms.sky_zenith[3] = 1.0f;

    uniforms.sky_horizon[0] = scene.sky_horizon.x;
    uniforms.sky_horizon[1] = scene.sky_horizon.y;
    uniforms.sky_horizon[2] = scene.sky_horizon.z;
    uniforms.sky_horizon[3] = 1.0f;

    uniforms.ground_bounce[0] = scene.ground_bounce.x;
    uniforms.ground_bounce[1] = scene.ground_bounce.y;
    uniforms.ground_bounce[2] = scene.ground_bounce.z;
    uniforms.ground_bounce[3] = 1.0f;

    id<MTLBuffer> uniform_buf = [impl_->device newBufferWithBytes:&uniforms
                                                           length:sizeof(uniforms)
                                                          options:MTLResourceStorageModeShared];

    auto executeFrame = [&]() -> double {
      id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];

      //Pass 1: 2048x2048 depth-only shadow pass
      if (cfg.enable_shadows && shad_inst_buf != nil) {
        MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
        sp.depthAttachment.texture = shadow_tex;
        sp.depthAttachment.loadAction = MTLLoadActionClear;
        sp.depthAttachment.storeAction = MTLStoreActionStore;
        sp.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:sp];
        [enc setRenderPipelineState:impl_->shadow_pso];
        [enc setDepthStencilState:impl_->depth_state];
        [enc setCullMode:MTLCullModeBack];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];
        [enc setVertexBuffer:uniform_buf offset:0 atIndex:1];

        for (const auto& b : shadow_batches) {
          const auto& gm = gpu_meshes[b.mesh_id];
          [enc setVertexBuffer:gm.vertex_buffer offset:0 atIndex:0];
          [enc setVertexBuffer:shad_inst_buf
                        offset:static_cast<NSUInteger>(b.base_offset) * sizeof(GpuInstanceData)
                       atIndex:2];
          [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                          indexCount:gm.index_count
                           indexType:MTLIndexTypeUInt32
                         indexBuffer:gm.index_buffer
                   indexBufferOffset:0
                       instanceCount:b.count];
        }
        [enc endEncoding];
      }

      //Pass 2: Sky gradient + instanced Cook-Torrance GGX PBR color pass
      {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color_tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
        rp.depthAttachment.texture = depth_tex;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        rp.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];

        // Fullscreen studio sky gradient
        [enc setRenderPipelineState:impl_->sky_pso];
        [enc setDepthStencilState:impl_->sky_depth_state];
        [enc setCullMode:MTLCullModeNone];
        [enc setFragmentBuffer:uniform_buf offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        // Instanced PBR geometry
        if (vis_inst_buf != nil) {
          [enc setRenderPipelineState:impl_->pbr_pso];
          [enc setDepthStencilState:impl_->depth_state];
          [enc setCullMode:MTLCullModeBack];
          [enc setFrontFacingWinding:MTLWindingCounterClockwise];
          [enc setVertexBuffer:uniform_buf offset:0 atIndex:1];
          [enc setFragmentBuffer:uniform_buf offset:0 atIndex:0];
          [enc setFragmentTexture:shadow_tex atIndex:0];

          for (const auto& b : vis_batches) {
            const auto& gm = gpu_meshes[b.mesh_id];
            [enc setVertexBuffer:gm.vertex_buffer offset:0 atIndex:0];
            [enc setVertexBuffer:vis_inst_buf
                          offset:static_cast<NSUInteger>(b.base_offset) * sizeof(GpuInstanceData)
                         atIndex:2];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:gm.index_count
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:gm.index_buffer
                     indexBufferOffset:0
                         instanceCount:b.count];
          }
        }
        [enc endEncoding];
      }

      [cmd commit];
      [cmd waitUntilCompleted];
      const double gpu_sec = [cmd GPUEndTime] - [cmd GPUStartTime];
      return gpu_sec > 0.0 ? gpu_sec * 1000.0 : 0.0;
    };

    for (std::uint32_t w = 0; w < cfg.warmup_frames; ++w) {
      (void)executeFrame();
    }

    const std::uint32_t n_timed = std::max(1u, cfg.timed_frames);
    double gpu_ms_sum = 0.0;
    const auto t_gpu0 = Clock::now();
    for (std::uint32_t f = 0; f < n_timed; ++f) {
      gpu_ms_sum += executeFrame();
    }
    const auto t_gpu1 = Clock::now();

    fb.width = cfg.width;
    fb.height = cfg.height;
    fb.rgba.resize(static_cast<std::size_t>(cfg.width) * cfg.height * 4u);
    const MTLRegion region = MTLRegionMake2D(0, 0, cfg.width, cfg.height);
    [color_tex getBytes:fb.rgba.data()
            bytesPerRow:static_cast<NSUInteger>(cfg.width) * 4u
             fromRegion:region
            mipmapLevel:0];

    const auto t_end = Clock::now();
    if (stats != nullptr) {
      stats->total_instances = static_cast<std::uint32_t>(scene.instances().size());
      stats->visible_instances = static_cast<std::uint32_t>(visible.size());
      stats->bvh_nodes_visited = bvh_nodes;
      stats->draw_calls = static_cast<std::uint32_t>(vis_batches.size());
      stats->triangles_submitted = submitted_tris;
      stats->cull_ms = std::chrono::duration<double, std::milli>(t_cull1 - t_cull0).count();
      const double wall_frame_ms =
          std::chrono::duration<double, std::milli>(t_gpu1 - t_gpu0).count() / static_cast<double>(n_timed);
      stats->render_ms = wall_frame_ms;
      stats->gpu_ms = gpu_ms_sum / static_cast<double>(n_timed);
      stats->shadow_ms = 0.0;
      stats->total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    }
  }
  return fb;
}

}  // namespace mpbr
