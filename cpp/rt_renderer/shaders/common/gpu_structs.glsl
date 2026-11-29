#pragma once

// Shared GLSL 460 std430 / std140 buffer & struct definitions matching src/pathtracer/GPUStructs.h.
// Note: Included after #version 460 core in compute/raster shaders.

const uint RT_INVALID_INDEX = 0xFFFFFFFFu;

const uint RT_MAT_FLAG_DOUBLE_SIDED    = 1u << 0;
const uint RT_MAT_FLAG_ALPHA_CUTOUT    = 1u << 1;
const uint RT_MAT_FLAG_HAS_ALBEDO_TEX  = 1u << 2;
const uint RT_MAT_FLAG_HAS_NORMAL_TEX  = 1u << 3;
const uint RT_MAT_FLAG_HAS_MR_TEX      = 1u << 4;
const uint RT_MAT_FLAG_HAS_EMISSIVE    = 1u << 5;

const uint RT_PT_FLAG_ENABLE_RR         = 1u << 0;
const uint RT_PT_FLAG_ENABLE_NEE        = 1u << 1;
const uint RT_PT_FLAG_ENABLE_OREN_NAYAR = 1u << 2;
const uint RT_PT_FLAG_SOLID_ENV         = 1u << 3;

struct BVHNodeGPU {
    vec4 minLeft;   // .xyz = aabbMin, floatBitsToUint(.w) = leftFirst
    vec4 maxCount;  // .xyz = aabbMax, floatBitsToUint(.w) = primCount (0 = internal)
};

struct TriangleGPU {
    vec4 v0_u0;     // .xyz = v0, .w = uv0.x
    vec4 v1_v0;     // .xyz = v1, .w = uv0.y
    vec4 v2_u1;     // .xyz = v2, .w = uv1.x
    vec4 n0_v1;     // .xyz = n0, .w = uv1.y
    vec4 n1_u2;     // .xyz = n1, .w = uv2.x
    vec4 n2_v2;     // .xyz = n2, .w = uv2.y
    uvec4 meta;     // .x = materialID, .y = objectID, .z = lightID, .w = flags
};

struct MaterialGPU {
    vec4 albedo_roughness;  // .rgb = albedo, .a = roughness
    vec4 emission_strength; // .rgb = emissionColor, .a = emissionStrength
    vec4 pbrParams;         // .x = metallic, .y = ior, .z = transmission, .w = absorptionDensity
    uvec4 texIndices_flags; // .x = albedoTex, .y = normalTex, .z = mrTex, .w = flags
};

struct LightGPU {
    vec4 v0_area;       // .xyz = v0, .w = triangleArea
    vec4 edge1_type;    // .xyz = v1 - v0, floatBitsToUint(.w) = lightType
    vec4 edge2_pad;     // .xyz = v2 - v0, floatBitsToUint(.w) = triangleIndex
    vec4 emission_pdf;  // .rgb = emissionColor * emissionStrength, .a = selectionPdf
};

#ifdef RT_USE_SSBO_BUFFERS
layout(std430, binding = 0) readonly buffer BVHBuffer {
    BVHNodeGPU nodes[];
};

layout(std430, binding = 1) readonly buffer TriangleBuffer {
    TriangleGPU triangles[];
};

layout(std430, binding = 2) readonly buffer MaterialBuffer {
    MaterialGPU materials[];
};

layout(std430, binding = 3) readonly buffer LightBuffer {
    LightGPU lights[];
};
#endif

#ifdef RT_USE_CAMERA_UBO
layout(std140, binding = 0) uniform CameraUBO {
    mat4 view;
    mat4 projection;
    mat4 invView;
    mat4 invProjection;
    vec4 position_fov;
    vec4 near_far_aspect_pad;
} u_Camera;
#endif

#ifdef RT_USE_PATHTRACER_UBO
layout(std140, binding = 1) uniform PathTracerParamsUBO {
    uvec4 dims_sample;
    uvec4 config;
    uvec4 sceneCounts;
    vec4 skyZenith_intensity;
    vec4 skyHorizon_pad;
} u_Params;
#endif

#ifdef RT_USE_DENOISER_UBO
layout(std140, binding = 2) uniform DenoiserParamsUBO {
    ivec4 dims_step;
    vec4 phiParams;
} u_Denoiser;
#endif

#ifdef RT_USE_RASTER_OBJECT_UBO
layout(std140, binding = 3) uniform RasterObjectUBO {
    mat4 model;
    mat4 normalMatrix;
    uvec4 objectMeta;
} u_Object;
#endif
