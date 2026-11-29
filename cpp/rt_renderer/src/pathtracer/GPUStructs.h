#pragma once

#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace RealityTransformer {

inline constexpr uint32_t kInvalidGPUIndex = 0xFFFFFFFFu;
inline constexpr uint32_t kInvalidGPUIindex = kInvalidGPUIndex; // Alias kept for existing E2E tests

namespace PathTracerParamFlags {
inline constexpr uint32_t None            = 0u;
inline constexpr uint32_t EnableRR        = 1u << 0;
inline constexpr uint32_t EnableNEE       = 1u << 1;
inline constexpr uint32_t EnableOrenNayar = 1u << 2;
inline constexpr uint32_t SolidColorEnv   = 1u << 3;
} // namespace PathTracerParamFlags

struct alignas(16) BVHNodeGPU {
    glm::vec4 minLeft{ 0.0f };   // .xyz = aabbMin, floatBitsToUint(.w) = leftFirst
    glm::vec4 maxCount{ 0.0f };  // .xyz = aabbMax, floatBitsToUint(.w) = primCount (0 = internal)
};

struct alignas(16) TriangleGPU {
    glm::vec4 v0_u0{ 0.0f };     // .xyz = v0, .w = uv0.x
    glm::vec4 v1_v0{ 0.0f };     // .xyz = v1, .w = uv0.y
    glm::vec4 v2_u1{ 0.0f };     // .xyz = v2, .w = uv1.x
    glm::vec4 n0_v1{ 0.0f };     // .xyz = n0, .w = uv1.y
    glm::vec4 n1_u2{ 0.0f };     // .xyz = n1, .w = uv2.x
    glm::vec4 n2_v2{ 0.0f };     // .xyz = n2, .w = uv2.y
    glm::uvec4 meta{ 0u, 0u, kInvalidGPUIndex, 0u }; // .x = materialID, .y = objectID, .z = lightID, .w = flags
};

struct alignas(16) MaterialGPU {
    glm::vec4 albedo_roughness{ 0.8f, 0.8f, 0.8f, 0.5f }; // .rgb = albedo, .a = roughness
    glm::vec4 emission_strength{ 0.0f };                  // .rgb = emissionColor, .a = emissionStrength
    glm::vec4 pbrParams{ 0.0f, 1.5f, 0.0f, 0.0f };        // .x = metallic, .y = ior, .z = transmission, .w = absorptionDensity
    glm::uvec4 texIndices_flags{
        kInvalidGPUIndex,
        kInvalidGPUIndex,
        kInvalidGPUIndex,
        0u
    }; // .x = albedoTex, .y = normalTex, .z = mrTex, .w = flags
};

struct alignas(16) LightGPU {
    glm::vec4 v0_area{ 0.0f };      // .xyz = v0, .w = triangleArea
    glm::vec4 edge1_type{ 0.0f };   // .xyz = v1 - v0, floatBitsToUint(.w) = lightType (0 = area tri)
    glm::vec4 edge2_pad{ 0.0f };    // .xyz = v2 - v0, floatBitsToUint(.w) = triangleIndex
    glm::vec4 emission_pdf{ 0.0f }; // .rgb = emissionColor * emissionStrength, .a = selectionPdf
};

struct alignas(16) CameraUBO {
    glm::mat4 view{ 1.0f };
    glm::mat4 projection{ 1.0f };
    glm::mat4 invView{ 1.0f };
    glm::mat4 invProjection{ 1.0f };
    glm::vec4 position_fov{ 0.0f, 1.0f, 4.0f, 0.78539816f }; // .xyz = position, .w = fovRadians
    glm::vec4 near_far_aspect_pad{ 0.05f, 1000.0f, 16.0f / 9.0f, 0.0f };
};

struct alignas(16) PathTracerParamsUBO {
    glm::uvec4 dims_sample{ 0u };      // .x = width, .y = height, .z = frameIndex, .w = accumulatedSamples
    glm::uvec4 config{ 0u };           // .x = maxBounces, .y = samplesPerFrame, .z = flags, .w = lightCount
    glm::uvec4 sceneCounts{ 0u };      // .x = nodeCount, .y = triangleCount, .z = rrMinBounce, .w = packedGroundColor
    glm::vec4 skyZenith_intensity{ 0.14f, 0.30f, 0.62f, 1.0f }; // .rgb = skyZenithColor, .a = envIntensity
    glm::vec4 skyHorizon_pad{ 0.68f, 0.80f, 0.94f, 0.0f };      // .rgb = skyHorizonColor, .a = 0.0f
};

struct alignas(16) DenoiserParamsUBO {
    glm::ivec4 dims_step{ 0 };                              // .x = width, .y = height, .z = stepWidth, .w = passIndex
    glm::vec4 phiParams{ 0.65f, 0.15f, 0.20f, 0.0f };       // .x = phiColor, .y = phiNormal, .z = phiAlbedo, .w = pad
};

struct alignas(16) RasterObjectUBO {
    glm::mat4 model{ 1.0f };
    glm::mat4 normalMatrix{ 1.0f };
    glm::uvec4 objectMeta{ 0u }; // .x = materialIndex, .y = entityID, .z = flags, .w = 0
};

// Compile-time std430 / std140 layout guarantees
static_assert(sizeof(BVHNodeGPU) == 32, "BVHNodeGPU must be 32 bytes");
static_assert(alignof(BVHNodeGPU) == 16, "BVHNodeGPU must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<BVHNodeGPU>, "BVHNodeGPU must be trivially copyable");
static_assert(std::is_standard_layout_v<BVHNodeGPU>, "BVHNodeGPU must be standard layout");
static_assert(offsetof(BVHNodeGPU, minLeft) == 0);
static_assert(offsetof(BVHNodeGPU, maxCount) == 16);

static_assert(sizeof(TriangleGPU) == 112, "TriangleGPU must be 112 bytes");
static_assert(alignof(TriangleGPU) == 16, "TriangleGPU must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<TriangleGPU>, "TriangleGPU must be trivially copyable");
static_assert(std::is_standard_layout_v<TriangleGPU>, "TriangleGPU must be standard layout");
static_assert(offsetof(TriangleGPU, v0_u0) == 0);
static_assert(offsetof(TriangleGPU, v1_v0) == 16);
static_assert(offsetof(TriangleGPU, v2_u1) == 32);
static_assert(offsetof(TriangleGPU, n0_v1) == 48);
static_assert(offsetof(TriangleGPU, n1_u2) == 64);
static_assert(offsetof(TriangleGPU, n2_v2) == 80);
static_assert(offsetof(TriangleGPU, meta) == 96);

static_assert(sizeof(MaterialGPU) == 64, "MaterialGPU must be 64 bytes");
static_assert(alignof(MaterialGPU) == 16, "MaterialGPU must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<MaterialGPU>, "MaterialGPU must be trivially copyable");
static_assert(std::is_standard_layout_v<MaterialGPU>, "MaterialGPU must be standard layout");
static_assert(offsetof(MaterialGPU, albedo_roughness) == 0);
static_assert(offsetof(MaterialGPU, emission_strength) == 16);
static_assert(offsetof(MaterialGPU, pbrParams) == 32);
static_assert(offsetof(MaterialGPU, texIndices_flags) == 48);

static_assert(sizeof(LightGPU) == 64, "LightGPU must be 64 bytes");
static_assert(alignof(LightGPU) == 16, "LightGPU must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<LightGPU>, "LightGPU must be trivially copyable");
static_assert(std::is_standard_layout_v<LightGPU>, "LightGPU must be standard layout");
static_assert(offsetof(LightGPU, v0_area) == 0);
static_assert(offsetof(LightGPU, edge1_type) == 16);
static_assert(offsetof(LightGPU, edge2_pad) == 32);
static_assert(offsetof(LightGPU, emission_pdf) == 48);

static_assert(sizeof(CameraUBO) == 288, "CameraUBO must be 288 bytes");
static_assert(alignof(CameraUBO) == 16, "CameraUBO must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<CameraUBO>, "CameraUBO must be trivially copyable");
static_assert(std::is_standard_layout_v<CameraUBO>, "CameraUBO must be standard layout");
static_assert(offsetof(CameraUBO, view) == 0);
static_assert(offsetof(CameraUBO, projection) == 64);
static_assert(offsetof(CameraUBO, invView) == 128);
static_assert(offsetof(CameraUBO, invProjection) == 192);
static_assert(offsetof(CameraUBO, position_fov) == 256);
static_assert(offsetof(CameraUBO, near_far_aspect_pad) == 272);

static_assert(sizeof(PathTracerParamsUBO) == 80, "PathTracerParamsUBO must be 80 bytes");
static_assert(alignof(PathTracerParamsUBO) == 16, "PathTracerParamsUBO must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<PathTracerParamsUBO>, "PathTracerParamsUBO must be trivially copyable");
static_assert(std::is_standard_layout_v<PathTracerParamsUBO>, "PathTracerParamsUBO must be standard layout");
static_assert(offsetof(PathTracerParamsUBO, dims_sample) == 0);
static_assert(offsetof(PathTracerParamsUBO, config) == 16);
static_assert(offsetof(PathTracerParamsUBO, sceneCounts) == 32);
static_assert(offsetof(PathTracerParamsUBO, skyZenith_intensity) == 48);
static_assert(offsetof(PathTracerParamsUBO, skyHorizon_pad) == 64);

static_assert(sizeof(DenoiserParamsUBO) == 32, "DenoiserParamsUBO must be 32 bytes");
static_assert(alignof(DenoiserParamsUBO) == 16, "DenoiserParamsUBO must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<DenoiserParamsUBO>, "DenoiserParamsUBO must be trivially copyable");
static_assert(std::is_standard_layout_v<DenoiserParamsUBO>, "DenoiserParamsUBO must be standard layout");
static_assert(offsetof(DenoiserParamsUBO, dims_step) == 0);
static_assert(offsetof(DenoiserParamsUBO, phiParams) == 16);

static_assert(sizeof(RasterObjectUBO) == 144, "RasterObjectUBO must be 144 bytes");
static_assert(alignof(RasterObjectUBO) == 16, "RasterObjectUBO must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<RasterObjectUBO>, "RasterObjectUBO must be trivially copyable");
static_assert(std::is_standard_layout_v<RasterObjectUBO>, "RasterObjectUBO must be standard layout");
static_assert(offsetof(RasterObjectUBO, model) == 0);
static_assert(offsetof(RasterObjectUBO, normalMatrix) == 64);
static_assert(offsetof(RasterObjectUBO, objectMeta) == 128);

} // namespace RealityTransformer
