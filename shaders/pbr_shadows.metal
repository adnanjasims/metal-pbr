#include <metal_stdlib>
using namespace metal;

constant float kPi = 3.14159265358979323846;

struct VertexIn {
  float3 position [[attribute(0)]];
  float3 normal   [[attribute(1)]];
  float2 uv       [[attribute(2)]];
};

struct FrameUniforms {
  float4x4 view_proj;
  float4x4 light_view_proj;
  float4 camera_pos;
  float4 light_dir_intensity;  // xyz = normalized direction from light, w = intensity
  float4 light_color_shadow;   // xyz = color, w = enable_shadows (0 or 1)
  float4 sky_zenith;
  float4 sky_horizon;
  float4 ground_bounce;
};

struct InstanceData {
  float4x4 model;
  float4x4 normal_matrix;
  float4 albedo_metallic;  // xyz = albedo, w = metallic
  float4 roughness_ao;     // x = roughness, y = ao
};

struct SkyOut {
  float4 position [[position]];
  float2 uv;
};

struct ShadowOut {
  float4 position [[position]];
};

struct PbrVertexOut {
  float4 position  [[position]];
  float3 world_pos;
  float3 world_norm;
  float4 light_clip;
  float4 albedo_metallic;
  float2 roughness_ao;
};

inline float3 aces_filmic(float3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

inline float3 linear_to_srgb(float3 c) {
  return pow(clamp(c, 0.0, 1.0), float3(1.0 / 2.2));
}

inline float distribution_ggx(float ndoth, float a2) {
  float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
  return a2 / max(kPi * denom * denom, 1e-6);
}

inline float geometry_schlick_ggx(float ndotx, float k) {
  return ndotx / max(ndotx * (1.0 - k) + k, 1e-6);
}

inline float3 fresnel_schlick(float cos_theta, float3 f0) {
  float f = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
  return f0 + (1.0 - f0) * f;
}

inline float3 fresnel_schlick_roughness(float cos_theta, float3 f0, float roughness) {
  float f = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
  return f0 + (max(float3(1.0 - roughness), f0) - f0) * f;
}

inline float3 sample_sky_gradient(float3 dir, float3 zenith, float3 horizon, float3 ground) {
  if (dir.y >= 0.0) {
    float t = pow(clamp(dir.y, 0.0, 1.0), 0.6);
    return mix(horizon, zenith, t);
  }
  return mix(horizon * 0.45, ground, clamp(-dir.y, 0.0, 1.0));
}

//Fullscreen triangle sky background (no vertex buffer needed)
vertex SkyOut sky_vertex(uint vid [[vertex_id]]) {
  float2 pos[3] = {
    float2(-1.0, -1.0),
    float2( 3.0, -1.0),
    float2(-1.0,  3.0)
  };
  SkyOut out;
  out.position = float4(pos[vid], 0.9999, 1.0);
  out.uv = float2(pos[vid].x * 0.5 + 0.5, 0.5 - pos[vid].y * 0.5);
  return out;
}

fragment float4 sky_fragment(SkyOut in [[stage_in]],
                             constant FrameUniforms& frame [[buffer(0)]]) {
  float grad = pow(clamp(1.0 - in.uv.y, 0.0, 1.0), 0.75);
  float3 linear = mix(frame.sky_horizon.xyz, frame.sky_zenith.xyz, grad);
  return float4(linear_to_srgb(aces_filmic(linear)), 1.0);
}

//Depth-only instanced directional shadow pass
vertex ShadowOut shadow_vertex(VertexIn in [[stage_in]],
                               constant FrameUniforms& frame [[buffer(1)]],
                               const device InstanceData* instances [[buffer(2)]],
                               uint iid [[instance_id]]) {
  const device InstanceData& inst = instances[iid];
  ShadowOut out;
  out.position = frame.light_view_proj * (inst.model * float4(in.position, 1.0));
  return out;
}

//Instanced PBR vertex shader
vertex PbrVertexOut pbr_vertex(VertexIn in [[stage_in]],
                               constant FrameUniforms& frame [[buffer(1)]],
                               const device InstanceData* instances [[buffer(2)]],
                               uint iid [[instance_id]]) {
  const device InstanceData& inst = instances[iid];
  float4 world = inst.model * float4(in.position, 1.0);
  PbrVertexOut out;
  out.position = frame.view_proj * world;
  out.world_pos = world.xyz;
  out.world_norm = normalize((inst.normal_matrix * float4(in.normal, 0.0)).xyz);
  out.light_clip = frame.light_view_proj * world;
  out.albedo_metallic = inst.albedo_metallic;
  out.roughness_ao = inst.roughness_ao.xy;
  return out;
}

//Cook-Torrance GGX PBR + 3x3 PCF directional shadows + ACES filmic tone mapping
fragment float4 pbr_fragment(PbrVertexOut in [[stage_in]],
                             constant FrameUniforms& frame [[buffer(0)]],
                             depth2d<float> shadow_map [[texture(0)]]) {
  float3 N = normalize(in.world_norm);
  float3 V = normalize(frame.camera_pos.xyz - in.world_pos);
  float3 L = normalize(-frame.light_dir_intensity.xyz);
  float3 H = normalize(V + L);

  float ndotv = max(dot(N, V), 1e-4);
  float ndotl = max(dot(N, L), 0.0);
  float ndoth = max(dot(N, H), 0.0);
  float hdotv = max(dot(H, V), 0.0);

  float3 albedo = in.albedo_metallic.xyz;
  float metal = clamp(in.albedo_metallic.w, 0.0, 1.0);
  float rough = clamp(in.roughness_ao.x, 0.04, 1.0);
  float ao = in.roughness_ao.y;

  float shadow_factor = 1.0;
  if (frame.light_color_shadow.w > 0.5) {
    float3 lndc = in.light_clip.xyz / max(in.light_clip.w, 1e-6);
    float2 suv = float2(lndc.x * 0.5 + 0.5, 0.5 - lndc.y * 0.5);
    if (lndc.z >= 0.0 && lndc.z <= 1.0 && suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0) {
      constexpr sampler shadow_sampler(coord::normalized, address::clamp_to_edge, filter::nearest);
      float2 texel = 1.0 / float2(shadow_map.get_width(), shadow_map.get_height());
      float bias = max(0.0028 * (1.0 - ndotl), 0.0008);
      float lit = 0.0;
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          float map_z = shadow_map.sample(shadow_sampler, suv + float2(dx, dy) * texel);
          lit += (lndc.z - bias <= map_z) ? 1.0 : 0.0;
        }
      }
      shadow_factor = lit / 9.0;
    }
  }

  float alpha = rough * rough;
  float a2 = alpha * alpha;
  float k = ((rough + 1.0) * (rough + 1.0)) * 0.125;

  float3 f0 = mix(float3(0.04), albedo, metal);
  float d = distribution_ggx(ndoth, a2);
  float g = geometry_schlick_ggx(ndotv, k) * geometry_schlick_ggx(ndotl, k);
  float3 f = fresnel_schlick(hdotv, f0);

  float3 specular = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
  float3 kd = (1.0 - f) * (1.0 - metal);
  float3 direct = (kd * albedo / kPi + specular)
      * frame.light_color_shadow.xyz * (frame.light_dir_intensity.w * ndotl * shadow_factor);

  float hemi_t = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
  float3 sky_irrad = mix(frame.ground_bounce.xyz,
                         mix(frame.sky_horizon.xyz, frame.sky_zenith.xyz, max(N.y, 0.0)),
                         hemi_t);
  float3 ambient_diff = sky_irrad * albedo * ((1.0 - metal) * 0.52 * ao);

  float3 R = normalize(reflect(-V, N));
  float3 env_spec = sample_sky_gradient(R, frame.sky_zenith.xyz, frame.sky_horizon.xyz, frame.ground_bounce.xyz);
  float3 f_env = fresnel_schlick_roughness(ndotv, f0, rough);
  float3 ambient_spec = env_spec * f_env * ((1.0 - rough * 0.68) * 0.72 * ao);

  float3 linear = direct + ambient_diff + ambient_spec;
  return float4(linear_to_srgb(aces_filmic(linear)), 1.0);
}
