#include "pathtracer/PathTracer.h"

#include "core/Logger.h"
#include "pathtracer/BVHBuilder.h"

#include <glm/geometric.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <vector>

namespace RealityTransformer {

namespace {

MaterialGPU PackMaterialGPU(const Material& mat) {
    MaterialGPU gpu{};
    gpu.albedo_roughness = glm::vec4(mat.albedo, mat.roughness);
    gpu.emission_strength = glm::vec4(mat.emissionColor, mat.emissionStrength);
    gpu.pbrParams = glm::vec4(mat.metallic, mat.ior, mat.transmission, mat.absorptionDensity);

    const auto packTexIdx = [](int32_t idx) -> uint32_t {
        return (idx >= 0) ? static_cast<uint32_t>(idx) : kInvalidGPUIndex;
    };
    gpu.texIndices_flags = glm::uvec4(
        packTexIdx(mat.albedoTextureIndex),
        packTexIdx(mat.normalTextureIndex),
        packTexIdx(mat.metallicRoughnessTextureIndex),
        mat.flags);
    return gpu;
}

bool SettingsRequireReset(const PathTracerSettings& a, const PathTracerSettings& b) noexcept {
    return a.maxBounces != b.maxBounces ||
           a.samplesPerFrame != b.samplesPerFrame ||
           a.enableRR != b.enableRR ||
           a.enableNEE != b.enableNEE ||
           a.enableOrenNayar != b.enableOrenNayar;
}

} // namespace

std::filesystem::path PathTracer::ResolveDefaultShadersDir() {
    std::error_code ec;
    const std::filesystem::path cwdShaders = std::filesystem::current_path(ec) / "shaders";
    if (!ec && std::filesystem::exists(cwdShaders / "pathtracer" / "pathtrace.comp")) {
        return cwdShaders;
    }
#ifdef REALITY_SHADERS_DIR
    const std::filesystem::path sourceShaders(REALITY_SHADERS_DIR);
    if (std::filesystem::exists(sourceShaders / "pathtracer" / "pathtrace.comp")) {
        return sourceShaders;
    }
#endif
    return cwdShaders;
}

std::optional<PathTracer> PathTracer::Create(
    uint32_t width,
    uint32_t height,
    const std::filesystem::path& shadersDir)
{
    if (width == 0u || height == 0u) {
        Logger::Error("PathTracer", "Cannot create PathTracer with zero dimensions.");
        return std::nullopt;
    }

    ShaderPreprocessOptions opts;
    opts.includeDirs = { shadersDir, shadersDir / "common" };

    std::string errLog;
    auto ptShader = ComputeShader::CreateFromFile(
        shadersDir / "pathtracer" / "pathtrace.comp",
        opts,
        &errLog);
    if (!ptShader || !ptShader->IsValid()) {
        Logger::Error("PathTracer", "Failed to compile pathtrace.comp:\n" + errLog);
        return std::nullopt;
    }

    auto accum = AccumulationBuffer::Create(width, height);
    auto denoiser = ATrousDenoiser::Create(width, height, shadersDir);
    if (!accum || !denoiser) {
        return std::nullopt;
    }

    auto bvhSSBO = SSBO::Create(sizeof(BVHNodeGPU), nullptr, BufferUsage::Dynamic);
    auto triSSBO = SSBO::Create(sizeof(TriangleGPU), nullptr, BufferUsage::Dynamic);
    auto matSSBO = SSBO::Create(sizeof(MaterialGPU), nullptr, BufferUsage::Dynamic);
    auto lightSSBO = SSBO::Create(sizeof(LightGPU), nullptr, BufferUsage::Dynamic);
    auto camUBO = UBO::Create(sizeof(CameraUBO), nullptr, BufferUsage::Dynamic);
    auto paramsUBO = UBO::Create(sizeof(PathTracerParamsUBO), nullptr, BufferUsage::Dynamic);

    if (!bvhSSBO || !triSSBO || !matSSBO || !lightSSBO || !camUBO || !paramsUBO) {
        Logger::Error("PathTracer", "Failed to create SSBOs/UBOs.");
        return std::nullopt;
    }

    PathTracer pt;
    pt.m_PathTraceShader = std::move(*ptShader);
    pt.m_Accum = std::move(*accum);
    pt.m_Denoiser = std::move(*denoiser);
    pt.m_BVHSSBO = std::move(*bvhSSBO);
    pt.m_TriangleSSBO = std::move(*triSSBO);
    pt.m_MaterialSSBO = std::move(*matSSBO);
    pt.m_LightSSBO = std::move(*lightSSBO);
    pt.m_CameraUBO = std::move(*camUBO);
    pt.m_ParamsUBO = std::move(*paramsUBO);
    pt.m_Width = width;
    pt.m_Height = height;
    return pt;
}

void PathTracer::Resize(uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) {
        return;
    }
    if (width == m_Width && height == m_Height) {
        return;
    }

    m_Accum.Resize(width, height);
    m_Denoiser.Resize(width, height);
    m_Width = std::min(m_Accum.GetWidth(), m_Denoiser.GetWidth());
    m_Height = std::min(m_Accum.GetHeight(), m_Denoiser.GetHeight());
}

void PathTracer::ResetAccumulation() {
    m_Accum.Reset();
}

void PathTracer::UploadMaterialsAndLights(const Scene& scene) {
    std::vector<MaterialGPU> gpuMaterials;
    gpuMaterials.reserve(scene.materials.size());
    for (const Material& mat : scene.materials) {
        gpuMaterials.push_back(PackMaterialGPU(mat));
    }
    m_MaterialSSBO.Upload(std::span<const MaterialGPU>(gpuMaterials));

    std::vector<LightGPU> gpuLights;
    bool triLightIdsChanged = false;

    for (uint32_t triIdx = 0; triIdx < static_cast<uint32_t>(m_CachedTriangles.size()); ++triIdx) {
        TriangleGPU& tri = m_CachedTriangles[triIdx];
        const uint32_t matID = tri.meta.x;
        if (matID >= scene.materials.size()) {
            continue;
        }
        const Material& mat = scene.materials[matID];
        if (tri.meta.w != mat.flags) {
            tri.meta.w = mat.flags;
            triLightIdsChanged = true;
        }
        if (!mat.IsEmissive()) {
            if (tri.meta.z != kInvalidGPUIndex) {
                tri.meta.z = kInvalidGPUIndex;
                triLightIdsChanged = true;
            }
            continue;
        }

        const glm::vec3 v0 = glm::vec3(tri.v0_u0);
        const glm::vec3 v1 = glm::vec3(tri.v1_v0);
        const glm::vec3 v2 = glm::vec3(tri.v2_u1);
        const glm::vec3 edge1 = v1 - v0;
        const glm::vec3 edge2 = v2 - v0;
        const float area = 0.5f * glm::length(glm::cross(edge1, edge2));
        if (!std::isfinite(area) || area <= 1e-12f) {
            if (tri.meta.z != kInvalidGPUIndex) {
                tri.meta.z = kInvalidGPUIndex;
                triLightIdsChanged = true;
            }
            continue;
        }

        const uint32_t lightID = static_cast<uint32_t>(gpuLights.size());
        if (tri.meta.z != lightID) {
            tri.meta.z = lightID;
            triLightIdsChanged = true;
        }

        LightGPU light{};
        light.v0_area = glm::vec4(v0, area);
        light.edge1_type = glm::vec4(edge1, std::bit_cast<float>(0u));
        light.edge2_pad = glm::vec4(edge2, std::bit_cast<float>(triIdx));
        light.emission_pdf = glm::vec4(mat.emissionColor * mat.emissionStrength, 0.0f);
        gpuLights.push_back(light);
    }

    if (!gpuLights.empty()) {
        const float selPdf = 1.0f / static_cast<float>(gpuLights.size());
        for (LightGPU& light : gpuLights) {
            light.emission_pdf.w = selPdf;
        }
    }

    m_LightCount = static_cast<uint32_t>(gpuLights.size());
    m_LightSSBO.Upload(std::span<const LightGPU>(gpuLights));

    if (triLightIdsChanged && !m_CachedTriangles.empty()) {
        m_TriangleSSBO.Upload(std::span<const TriangleGPU>(m_CachedTriangles));
    }
}

void PathTracer::SyncScene(Scene& scene) {
    if (!IsValid()) {
        return;
    }

    scene.UpdateTransforms();

    bool camDirtyReset = false;
    if (scene.camera.ConsumeDirtyFlag()) {
        camDirtyReset = true;
    }

    m_Environment = scene.environment;

    if (scene.IsGeometryDirty() || !m_HasSyncedScene) {
        BVHBuildResult bvh = BVHBuilder::Build(scene);

        m_TotalTriangles = bvh.totalTriangles;
        m_NodeCount = bvh.nodeCount;
        m_BVHDepth = bvh.bvhDepth;
        m_LightCount = static_cast<uint32_t>(bvh.lights.size());
        m_CachedTriangles = std::move(bvh.triangles);

        m_BVHSSBO.Upload(std::span<const BVHNodeGPU>(bvh.nodes));
        m_TriangleSSBO.Upload(std::span<const TriangleGPU>(m_CachedTriangles));

        std::vector<MaterialGPU> gpuMaterials;
        gpuMaterials.reserve(scene.materials.size());
        for (const Material& mat : scene.materials) {
            gpuMaterials.push_back(PackMaterialGPU(mat));
        }
        m_MaterialSSBO.Upload(std::span<const MaterialGPU>(gpuMaterials));
        m_LightSSBO.Upload(std::span<const LightGPU>(bvh.lights));

        scene.ClearGeometryDirty();
        scene.ClearMaterialsDirty();
        scene.ClearEnvironmentDirty();

        ++m_BVHRebuildCount;
        m_HasSyncedScene = true;
        ResetAccumulation();
        return;
    }

    bool needReset = false;

    if (scene.IsMaterialsDirty()) {
        UploadMaterialsAndLights(scene);
        scene.ClearMaterialsDirty();
        needReset = true;
    }

    if (scene.IsEnvironmentDirty()) {
        scene.ClearEnvironmentDirty();
        needReset = true;
    }

    if (needReset || camDirtyReset) {
        ResetAccumulation();
    }
}

void PathTracer::Render(const Camera& camera, const PathTracerSettings& settings) {
    if (!IsValid() || m_Width == 0u || m_Height == 0u) {
        return;
    }

    const glm::mat4& view = camera.GetView();
    const glm::mat4& proj = camera.GetProjection();
    const uint32_t camW = camera.GetViewportWidth();
    const uint32_t camH = camera.GetViewportHeight();

    bool resetNeeded = !m_HasRenderedFrame;

    if (m_HasRenderedFrame) {
        if (view != m_CachedView ||
            proj != m_CachedProjection ||
            camW != m_CachedCamWidth ||
            camH != m_CachedCamHeight ||
            SettingsRequireReset(settings, m_LastSettings)) {
            resetNeeded = true;
        }
    }

    if (resetNeeded) {
        ResetAccumulation();
    }

    m_CachedView = view;
    m_CachedProjection = proj;
    m_CachedCamWidth = camW;
    m_CachedCamHeight = camH;
    m_LastSettings = settings;
    m_HasRenderedFrame = true;

    const uint32_t maxBounces = std::clamp(settings.maxBounces, 1u, 16u);
    const uint32_t spp = std::clamp(settings.samplesPerFrame, 1u, 8u);

    CameraUBO camUBO{};
    camUBO.view = view;
    camUBO.projection = proj;
    camUBO.invView = camera.GetInvView();
    camUBO.invProjection = camera.GetInvProjection();
    camUBO.position_fov = glm::vec4(camera.GetPosition(), glm::radians(camera.GetFovDegrees()));
    camUBO.near_far_aspect_pad = glm::vec4(
        camera.GetNearPlane(),
        camera.GetFarPlane(),
        camera.GetAspectRatio(),
        0.0f);
    m_CameraUBO.Upload(camUBO);

    uint32_t ptFlags = PathTracerParamFlags::None;
    if (settings.enableRR) {
        ptFlags |= PathTracerParamFlags::EnableRR;
    }
    if (settings.enableNEE) {
        ptFlags |= PathTracerParamFlags::EnableNEE;
    }
    if (settings.enableOrenNayar) {
        ptFlags |= PathTracerParamFlags::EnableOrenNayar;
    }
    if (m_Environment.type == EnvironmentType::SolidColor) {
        ptFlags |= PathTracerParamFlags::SolidColorEnv;
    }

    const auto packChannel = [](float v) -> uint32_t {
        return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)) & 0xFFu;
    };
    const uint32_t packedGround =
        (packChannel(m_Environment.groundColor.r)) |
        (packChannel(m_Environment.groundColor.g) << 8u) |
        (packChannel(m_Environment.groundColor.b) << 16u);

    PathTracerParamsUBO paramsUBO{};
    paramsUBO.dims_sample = glm::uvec4(m_Width, m_Height, m_FrameIndex, m_Accum.GetSampleCount());
    paramsUBO.config = glm::uvec4(maxBounces, spp, ptFlags, m_LightCount);
    paramsUBO.sceneCounts = glm::uvec4(m_NodeCount, m_TotalTriangles, 3u, packedGround);
    paramsUBO.skyZenith_intensity = glm::vec4(m_Environment.skyZenithColor, m_Environment.intensity);
    paramsUBO.skyHorizon_pad = glm::vec4(m_Environment.skyHorizonColor, 0.0f);
    m_ParamsUBO.Upload(paramsUBO);

    m_BVHSSBO.BindBase(0);
    m_TriangleSSBO.BindBase(1);
    m_MaterialSSBO.BindBase(2);
    m_LightSSBO.BindBase(3);
    m_CameraUBO.BindBase(0);
    m_ParamsUBO.BindBase(1);

    m_Accum.GetAccumulationTexture().BindImage(0, GL_READ_WRITE, GL_RGBA32F);
    m_Accum.GetAlbedoTexture().BindImage(1, GL_WRITE_ONLY, GL_RGBA16F);
    m_Accum.GetNormalTexture().BindImage(2, GL_WRITE_ONLY, GL_RGBA16F);
    m_Accum.GetHeatmapTexture().BindImage(3, GL_WRITE_ONLY, GL_R32F);

    const uint32_t groupsX = (m_Width + 7u) / 8u;
    const uint32_t groupsY = (m_Height + 7u) / 8u;
    m_PathTraceShader.Dispatch(
        groupsX,
        groupsY,
        1u,
        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

    for (GLuint unit = 0u; unit < 4u; ++unit) {
        glBindImageTexture(unit, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    }
    ComputeShader::Unbind();

    m_Accum.AdvanceSampleCount(spp);
    ++m_FrameIndex;

    if (settings.enableDenoiser) {
        m_Denoiser.Denoise(
            m_Accum.GetAccumulationTexture(),
            m_Accum.GetAlbedoTexture(),
            m_Accum.GetNormalTexture(),
            settings.denoiser);
    }
    m_LastDenoised = settings.enableDenoiser;
}

} // namespace RealityTransformer
