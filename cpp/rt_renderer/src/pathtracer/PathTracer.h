#pragma once

#include "pathtracer/ATrousDenoiser.h"
#include "pathtracer/AccumulationBuffer.h"
#include "pathtracer/GPUStructs.h"
#include "rhi/Buffer.h"
#include "rhi/ComputeShader.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <glm/mat4x4.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace RealityTransformer {

struct PathTracerSettings {
    uint32_t maxBounces = 8u;
    uint32_t samplesPerFrame = 1u;
    bool enableRR = true;
    bool enableNEE = true;
    bool enableOrenNayar = true;
    bool enableDenoiser = true;
    DenoiserSettings denoiser{};
};

class PathTracer {
public:
    PathTracer() = default;

    static std::filesystem::path ResolveDefaultShadersDir();

    static std::optional<PathTracer> Create(
        uint32_t width,
        uint32_t height,
        const std::filesystem::path& shadersDir = ResolveDefaultShadersDir());

    void Resize(uint32_t width, uint32_t height);
    void SyncScene(Scene& scene);
    void ResetAccumulation();
    void Render(const Camera& camera, const PathTracerSettings& settings = {});

    uint32_t GetAccumulatedSamples() const noexcept { return m_Accum.GetSampleCount(); }
    uint32_t GetFrameIndex() const noexcept { return m_FrameIndex; }
    uint32_t GetTotalTriangles() const noexcept { return m_TotalTriangles; }
    uint32_t GetBVHDepth() const noexcept { return m_BVHDepth; }
    uint32_t GetBVHNodeCount() const noexcept { return m_NodeCount; }
    uint32_t GetLightCount() const noexcept { return m_LightCount; }
    uint32_t GetBVHRebuildCount() const noexcept { return m_BVHRebuildCount; }

    const Texture2D& GetHDRTexture() const noexcept { return m_Accum.GetAccumulationTexture(); }
    const Texture2D& GetDenoisedTexture() const noexcept { return m_Denoiser.GetOutputTexture(); }
    const Texture2D& GetOutputTexture() const noexcept {
        return m_LastDenoised ? m_Denoiser.GetOutputTexture() : m_Accum.GetAccumulationTexture();
    }
    const Texture2D& GetAlbedoGBuffer() const noexcept { return m_Accum.GetAlbedoTexture(); }
    const Texture2D& GetNormalGBuffer() const noexcept { return m_Accum.GetNormalTexture(); }
    const Texture2D& GetHeatmapTexture() const noexcept { return m_Accum.GetHeatmapTexture(); }

    bool IsValid() const noexcept {
        return m_PathTraceShader.IsValid() &&
               m_Accum.IsValid() &&
               m_Denoiser.IsValid() &&
               m_BVHSSBO.IsValid() &&
               m_TriangleSSBO.IsValid() &&
               m_MaterialSSBO.IsValid() &&
               m_LightSSBO.IsValid() &&
               m_CameraUBO.IsValid() &&
               m_ParamsUBO.IsValid();
    }

private:
    void UploadMaterialsAndLights(const Scene& scene);

    ComputeShader m_PathTraceShader;
    AccumulationBuffer m_Accum;
    ATrousDenoiser m_Denoiser;

    SSBO m_BVHSSBO;
    SSBO m_TriangleSSBO;
    SSBO m_MaterialSSBO;
    SSBO m_LightSSBO;
    UBO m_CameraUBO;
    UBO m_ParamsUBO;

    std::vector<TriangleGPU> m_CachedTriangles;
    EnvironmentSettings m_Environment{};
    PathTracerSettings m_LastSettings{};

    glm::mat4 m_CachedView{ 1.0f };
    glm::mat4 m_CachedProjection{ 1.0f };
    uint32_t m_CachedCamWidth = 0;
    uint32_t m_CachedCamHeight = 0;

    uint32_t m_Width = 0;
    uint32_t m_Height = 0;
    uint32_t m_FrameIndex = 0;
    uint32_t m_TotalTriangles = 0;
    uint32_t m_NodeCount = 0;
    uint32_t m_BVHDepth = 0;
    uint32_t m_LightCount = 0;
    uint32_t m_BVHRebuildCount = 0;

    bool m_HasSyncedScene = false;
    bool m_HasRenderedFrame = false;
    bool m_LastDenoised = false;
};

} // namespace RealityTransformer
