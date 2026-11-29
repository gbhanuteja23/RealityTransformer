#include "TestHarness.h"

#include "core/Window.h"
#include "pathtracer/GPULayoutVerifier.h"
#include "pathtracer/PathTracer.h"
#include "rhi/GLCheck.h"
#include "scene/BuiltinScenes.h"
#include "scene/Scene.h"

#include <glad/gl.h>
#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace RealityTransformer;

namespace {

WindowSpec MakeHiddenGLSpec() {
    WindowSpec spec;
    spec.title = "M3 PathTracer GL Runtime Tests";
    spec.width = 256;
    spec.height = 256;
    spec.visible = false;
    spec.vsync = false;
    spec.debugContext = true;
    return spec;
}

std::vector<float> ReadTextureRGBA32F(const Texture2D& tex) {
    std::vector<float> data(static_cast<size_t>(tex.GetWidth()) * tex.GetHeight() * 4u, 0.0f);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTextureImage(
        tex.GetID(),
        0,
        GL_RGBA,
        GL_FLOAT,
        static_cast<GLsizei>(data.size() * sizeof(float)),
        data.data());
    return data;
}

std::vector<float> ReadTextureR32F(const Texture2D& tex) {
    std::vector<float> data(static_cast<size_t>(tex.GetWidth()) * tex.GetHeight(), 0.0f);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTextureImage(
        tex.GetID(),
        0,
        GL_RED,
        GL_FLOAT,
        static_cast<GLsizei>(data.size() * sizeof(float)),
        data.data());
    return data;
}

bool AllFinite(const std::vector<float>& buf) {
    for (float v : buf) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

float ComputeMeanAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    const size_t n = a.size() / 4u;
    for (size_t i = 0; i < n; ++i) {
        sum += std::abs(a[i * 4u + 0u] - b[i * 4u + 0u]);
        sum += std::abs(a[i * 4u + 1u] - b[i * 4u + 1u]);
        sum += std::abs(a[i * 4u + 2u] - b[i * 4u + 2u]);
    }
    return static_cast<float>(sum / static_cast<double>(n * 3u));
}

float ComputeROILaplacianVariance(
    const std::vector<float>& img,
    uint32_t width,
    uint32_t x0,
    uint32_t x1,
    uint32_t y0,
    uint32_t y1)
{
    double sumSq = 0.0;
    size_t count = 0;
    for (uint32_t y = y0 + 1u; y + 1u < y1; ++y) {
        for (uint32_t x = x0 + 1u; x + 1u < x1; ++x) {
            const size_t c = (static_cast<size_t>(y) * width + x) * 4u;
            const size_t l = (static_cast<size_t>(y) * width + (x - 1u)) * 4u;
            const size_t r = (static_cast<size_t>(y) * width + (x + 1u)) * 4u;
            const size_t d = (static_cast<size_t>(y - 1u) * width + x) * 4u;
            const size_t u = (static_cast<size_t>(y + 1u) * width + x) * 4u;
            for (size_t ch = 0; ch < 3u; ++ch) {
                const double avg = 0.25 * (img[l + ch] + img[r + ch] + img[d + ch] + img[u + ch]);
                const double diff = static_cast<double>(img[c + ch]) - avg;
                sumSq += diff * diff;
            }
            ++count;
        }
    }
    return count > 0 ? static_cast<float>(sumSq / static_cast<double>(count * 3u)) : 0.0f;
}

Mesh MakeQuadMesh(
    const glm::vec3& v0,
    const glm::vec3& v1,
    const glm::vec3& v2,
    const glm::vec3& v3,
    const glm::vec3& normal,
    std::string name)
{
    Mesh mesh;
    mesh.name = std::move(name);
    mesh.vertices = {
        { v0, normal, { 0.0f, 0.0f } },
        { v1, normal, { 1.0f, 0.0f } },
        { v2, normal, { 1.0f, 1.0f } },
        { v3, normal, { 0.0f, 1.0f } }
    };
    mesh.indices = { 0u, 1u, 2u, 0u, 2u, 3u };
    mesh.ComputeBounds();
    return mesh;
}

struct GeomLuminanceStats {
    double mean = 0.0;
    float maxVal = 0.0f;
    size_t count = 0;
};

GeomLuminanceStats ComputeGeomLuminanceStats(
    const std::vector<float>& hdr,
    const std::vector<float>& normal)
{
    GeomLuminanceStats stats;
    const size_t pixelCount = normal.size() / 4u;
    double sum = 0.0;
    for (size_t i = 0; i < pixelCount; ++i) {
        if (normal[i * 4u + 3u] <= 0.5f) {
            continue;
        }
        const float r = hdr[i * 4u + 0u];
        const float g = hdr[i * 4u + 1u];
        const float b = hdr[i * 4u + 2u];
        sum += (static_cast<double>(r) + static_cast<double>(g) + static_cast<double>(b)) / 3.0;
        stats.maxVal = std::max(stats.maxVal, std::max(r, std::max(g, b)));
        ++stats.count;
    }
    if (stats.count > 0u) {
        stats.mean = sum / static_cast<double>(stats.count);
    }
    return stats;
}

} // namespace

RT_TEST_CASE(PathTracerGL_LayoutVerifierAllAndUBOs) {
    auto win = Window::Create(MakeHiddenGLSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    const auto shadersDir = PathTracer::ResolveDefaultShadersDir();
    RT_EXPECT_TRUE(GPULayoutVerifier::VerifyAll(shadersDir));
    RT_EXPECT_TRUE(GPULayoutVerifier::VerifyUBOs(shadersDir));
    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("PathTracerGL_LayoutVerifier", { 0u, 0u, true, true }));
}

RT_TEST_CASE(PathTracerGL_CornellBoxConvergenceAndPhysicalSanity) {
    auto win = Window::Create(MakeHiddenGLSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    constexpr uint32_t kSize = 128u;
    Scene scene;
    RT_EXPECT_TRUE(BuiltinScenes::LoadCornellBox(scene));
    scene.camera.SetViewportSize(kSize, kSize);

    auto pt = PathTracer::Create(kSize, kSize);
    RT_EXPECT_TRUE(pt.has_value());
    if (!pt) {
        return;
    }

    pt->SyncScene(scene);
    RT_EXPECT_TRUE(pt->GetTotalTriangles() > 0u);
    RT_EXPECT_TRUE(pt->GetBVHDepth() > 0u && pt->GetBVHDepth() <= 64u);
    RT_EXPECT_EQ(pt->GetLightCount(), uint32_t{ 2 });

    PathTracerSettings settings;
    settings.maxBounces = 6u;
    settings.samplesPerFrame = 1u;
    settings.enableRR = true;
    settings.enableNEE = true;
    settings.enableOrenNayar = true;
    settings.enableDenoiser = false;

    pt->Render(scene.camera, settings);
    const std::vector<float> frame1 = ReadTextureRGBA32F(pt->GetHDRTexture());
    RT_EXPECT_TRUE(AllFinite(frame1));

    pt->Render(scene.camera, settings);
    const std::vector<float> frame2 = ReadTextureRGBA32F(pt->GetHDRTexture());
    RT_EXPECT_TRUE(AllFinite(frame2));
    const float earlyDelta = ComputeMeanAbsDiff(frame1, frame2);

    for (uint32_t i = 2u; i < 31u; ++i) {
        pt->Render(scene.camera, settings);
    }
    const std::vector<float> frame31 = ReadTextureRGBA32F(pt->GetHDRTexture());
    pt->Render(scene.camera, settings);
    const std::vector<float> frame32 = ReadTextureRGBA32F(pt->GetHDRTexture());
    RT_EXPECT_TRUE(AllFinite(frame32));
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 32 });

    const float lateDelta = ComputeMeanAbsDiff(frame31, frame32);
    RT_EXPECT_TRUE(earlyDelta > 0.0f);
    RT_EXPECT_TRUE(lateDelta < earlyDelta * 0.35f);

    // Physical sanity checks on converged frame32:
    // Center region (glass sphere / box interior) has non-zero finite luminance
    double centerLum = 0.0;
    for (uint32_t y = 32u; y < 96u; ++y) {
        for (uint32_t x = 32u; x < 96u; ++x) {
            const size_t idx = (static_cast<size_t>(y) * kSize + x) * 4u;
            centerLum += frame32[idx + 0u] + frame32[idx + 1u] + frame32[idx + 2u];
        }
    }
    RT_EXPECT_TRUE(centerLum > 10.0);

    // Left wall (around x=20, y=64) should be red-tinted (R > G, B)
    const size_t leftIdx = (64u * kSize + 20u) * 4u;
    RT_EXPECT_TRUE(frame32[leftIdx + 0u] > frame32[leftIdx + 1u]);
    RT_EXPECT_TRUE(frame32[leftIdx + 0u] > frame32[leftIdx + 2u]);

    // Right wall (around x=108, y=64) should be green-tinted (G > R, B)
    const size_t rightIdx = (64u * kSize + 108u) * 4u;
    RT_EXPECT_TRUE(frame32[rightIdx + 1u] > frame32[rightIdx + 0u]);
    RT_EXPECT_TRUE(frame32[rightIdx + 1u] > frame32[rightIdx + 2u]);

    // Glass sphere center (near x=64, y=46) transmits light (non-black)
    const size_t glassIdx = (46u * kSize + 64u) * 4u;
    const float glassLum = frame32[glassIdx + 0u] + frame32[glassIdx + 1u] + frame32[glassIdx + 2u];
    RT_EXPECT_TRUE(glassLum > 0.05f);

    // G-buffers and BVH heatmap checks
    const std::vector<float> albedo = ReadTextureRGBA32F(pt->GetAlbedoGBuffer());
    const std::vector<float> normal = ReadTextureRGBA32F(pt->GetNormalGBuffer());
    const std::vector<float> heatmap = ReadTextureR32F(pt->GetHeatmapTexture());
    RT_EXPECT_TRUE(AllFinite(albedo));
    RT_EXPECT_TRUE(AllFinite(normal));
    RT_EXPECT_TRUE(AllFinite(heatmap));

    const size_t centerPix = 64u * kSize + 64u;
    RT_EXPECT_EQ(albedo[centerPix * 4u + 3u], 1.0f);
    RT_EXPECT_EQ(normal[centerPix * 4u + 3u], 1.0f);
    const glm::vec3 nVec(normal[centerPix * 4u + 0u], normal[centerPix * 4u + 1u], normal[centerPix * 4u + 2u]);
    RT_EXPECT_TRUE(std::abs(glm::length(nVec) - 1.0f) < 1e-2f);
    RT_EXPECT_TRUE(heatmap[centerPix] > 0.0f);

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("PathTracerGL_CornellBox", { 0u, 0u, true, true }));
}

RT_TEST_CASE(PathTracerGL_AccumulationResetAndNonResetInvariants) {
    auto win = Window::Create(MakeHiddenGLSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    Scene scene;
    RT_EXPECT_TRUE(BuiltinScenes::LoadCornellBox(scene));
    scene.camera.SetViewportSize(64u, 64u);

    auto pt = PathTracer::Create(64u, 64u);
    RT_EXPECT_TRUE(pt.has_value());
    if (!pt) {
        return;
    }

    pt->SyncScene(scene);
    const uint32_t initialRebuilds = pt->GetBVHRebuildCount();
    RT_EXPECT_EQ(initialRebuilds, uint32_t{ 1 });

    PathTracerSettings settings;
    settings.enableDenoiser = false;
    for (int i = 0; i < 4; ++i) {
        pt->Render(scene.camera, settings);
    }
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 4 });

    // 1. Material dirty resets accumulation WITHOUT BVH rebuild
    scene.materials[1].albedo = { 0.8f, 0.2f, 0.2f };
    scene.MarkMaterialsDirty();
    pt->SyncScene(scene);
    RT_EXPECT_EQ(pt->GetBVHRebuildCount(), initialRebuilds);
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 0 });

    pt->Render(scene.camera, settings);
    pt->Render(scene.camera, settings);
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 2 });

    // 2. Geometry dirty triggers BVH rebuild AND resets accumulation
    scene.MarkGeometryDirty();
    pt->SyncScene(scene);
    RT_EXPECT_EQ(pt->GetBVHRebuildCount(), initialRebuilds + 1u);
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 0 });

    pt->Render(scene.camera, settings);
    pt->Render(scene.camera, settings);
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 2 });

    // 3. Environment dirty resets accumulation without BVH rebuild
    scene.MarkEnvironmentDirty();
    pt->SyncScene(scene);
    RT_EXPECT_EQ(pt->GetBVHRebuildCount(), initialRebuilds + 1u);
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 0 });

    pt->Render(scene.camera, settings);
    pt->Render(scene.camera, settings);
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 2 });

    // 4. Camera change resets accumulation
    scene.camera.SetPosition({ 0.2f, 1.0f, 3.60f });
    pt->SyncScene(scene);
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 0 });

    pt->Render(scene.camera, settings);
    pt->Render(scene.camera, settings);
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 2 });

    // 5. Settings change (maxBounces) resets accumulation
    settings.maxBounces = 4u;
    pt->Render(scene.camera, settings);
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 1 });

    // 6. Toggling denoiser MUST NOT reset accumulation
    settings.enableDenoiser = true;
    pt->Render(scene.camera, settings);
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 2 });
    settings.enableDenoiser = false;
    pt->Render(scene.camera, settings);
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 3 });

    // 7. Resize resets accumulation
    pt->Resize(96u, 96u);
    RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 0 });

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("PathTracerGL_Resets", { 0u, 0u, true, true }));
}

RT_TEST_CASE(PathTracerGL_ATrousDenoiserReducesVarianceAndShowcaseRenders) {
    auto win = Window::Create(MakeHiddenGLSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    // Part A: À-Trous variance reduction on 1-spp Cornell Box
    {
        constexpr uint32_t kSize = 128u;
        Scene scene;
        RT_EXPECT_TRUE(BuiltinScenes::LoadCornellBox(scene));
        scene.camera.SetViewportSize(kSize, kSize);

        auto pt = PathTracer::Create(kSize, kSize);
        RT_EXPECT_TRUE(pt.has_value());
        if (!pt) {
            return;
        }
        pt->SyncScene(scene);

        PathTracerSettings settings;
        settings.maxBounces = 6u;
        settings.samplesPerFrame = 1u;
        settings.enableDenoiser = true;

        pt->Render(scene.camera, settings);
        RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 1 });

        const std::vector<float> raw = ReadTextureRGBA32F(pt->GetHDRTexture());
        const std::vector<float> denoised = ReadTextureRGBA32F(pt->GetDenoisedTexture());
        RT_EXPECT_TRUE(AllFinite(raw));
        RT_EXPECT_TRUE(AllFinite(denoised));

        // Flat back wall upper ROI (above spheres y<=50 and below ceiling corner y~97): x in [40, 88], y in [60, 90]
        const float rawVar = ComputeROILaplacianVariance(raw, kSize, 40u, 88u, 60u, 90u);
        const float denVar = ComputeROILaplacianVariance(denoised, kSize, 40u, 88u, 60u, 90u);
        RT_EXPECT_TRUE(rawVar > 0.0f);
        RT_EXPECT_TRUE(denVar < rawVar * 0.7f);

        // Edge preservation: left red wall and right green wall remain distinct
        const size_t leftIdx = (64u * kSize + 20u) * 4u;
        const size_t rightIdx = (64u * kSize + 108u) * 4u;
        RT_EXPECT_TRUE(denoised[leftIdx + 0u] > denoised[leftIdx + 1u]);
        RT_EXPECT_TRUE(denoised[rightIdx + 1u] > denoised[rightIdx + 0u]);
    }

    // Part B: PBR Showcase multi-mesh + procedural sky gradient
    {
        constexpr uint32_t kSize = 96u;
        Scene showcase;
        RT_EXPECT_TRUE(BuiltinScenes::LoadPBRShowcase(showcase));
        showcase.camera.SetViewportSize(kSize, kSize);

        auto pt = PathTracer::Create(kSize, kSize);
        RT_EXPECT_TRUE(pt.has_value());
        if (!pt) {
            return;
        }
        pt->SyncScene(showcase);
        RT_EXPECT_TRUE(pt->GetTotalTriangles() > 10000u);
        RT_EXPECT_EQ(pt->GetLightCount(), uint32_t{ 4 });

        PathTracerSettings settings;
        settings.maxBounces = 4u;
        settings.samplesPerFrame = 2u;
        settings.enableDenoiser = true;

        pt->Render(showcase.camera, settings);
        RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 2 });

        const std::vector<float> hdr = ReadTextureRGBA32F(pt->GetOutputTexture());
        const std::vector<float> normal = ReadTextureRGBA32F(pt->GetNormalGBuffer());
        RT_EXPECT_TRUE(AllFinite(hdr));
        RT_EXPECT_TRUE(AllFinite(normal));

        bool sawSky = false;
        bool sawGeom = false;
        for (size_t i = 0; i < static_cast<size_t>(kSize) * kSize; ++i) {
            if (normal[i * 4u + 3u] < 0.5f) {
                sawSky = true;
                RT_EXPECT_TRUE(hdr[i * 4u + 2u] > 0.0f);
            } else {
                sawGeom = true;
            }
        }
        RT_EXPECT_TRUE(sawSky);
        RT_EXPECT_TRUE(sawGeom);
    }

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("PathTracerGL_DenoiserAndShowcase", { 0u, 0u, true, true }));
}

RT_TEST_CASE(PathTracerGL_WhiteFurnaceDielectricEnergyConservation) {
    auto win = Window::Create(MakeHiddenGLSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    constexpr uint32_t kSize = 64u;
    for (const float roughness : { 0.0f, 0.5f, 1.0f }) {
        Scene scene;
        scene.environment.type = EnvironmentType::SolidColor;
        scene.environment.skyHorizonColor = { 1.0f, 1.0f, 1.0f };
        scene.environment.intensity = 1.0f;
        scene.camera.SetViewportSize(kSize, kSize);
        scene.camera.LookAt({ 0.0f, 0.0f, 2.5f }, { 0.0f, 0.0f, 0.0f });

        Material mat;
        mat.name = "FurnaceDielectric";
        mat.albedo = { 1.0f, 1.0f, 1.0f };
        mat.roughness = roughness;
        mat.metallic = 0.0f;
        mat.ior = 1.5f;
        mat.transmission = 0.0f;
        const uint32_t matIdx = scene.AddMaterial(std::move(mat));

        Mesh sphere = Mesh::CreateUVSphere(1.0f, 32u, 48u, "FurnaceSphere");
        const uint32_t meshIdx = scene.AddMesh(std::move(sphere));
        scene.CreateEntity("Sphere", static_cast<int32_t>(meshIdx), static_cast<int32_t>(matIdx));

        auto pt = PathTracer::Create(kSize, kSize);
        RT_EXPECT_TRUE(pt.has_value());
        if (!pt) {
            return;
        }
        pt->SyncScene(scene);

        PathTracerSettings settings;
        settings.maxBounces = 12u;
        settings.samplesPerFrame = 8u;
        settings.enableRR = false;
        settings.enableNEE = true;
        settings.enableOrenNayar = false;
        settings.enableDenoiser = false;

        for (uint32_t f = 0u; f < 32u; ++f) {
            pt->Render(scene.camera, settings);
        }
        RT_EXPECT_EQ(pt->GetAccumulatedSamples(), uint32_t{ 256 });

        const std::vector<float> hdr = ReadTextureRGBA32F(pt->GetHDRTexture());
        const std::vector<float> normal = ReadTextureRGBA32F(pt->GetNormalGBuffer());
        RT_EXPECT_TRUE(AllFinite(hdr));
        RT_EXPECT_TRUE(AllFinite(normal));

        const GeomLuminanceStats stats = ComputeGeomLuminanceStats(hdr, normal);
        RT_EXPECT_TRUE(stats.count > 500u);
        RT_EXPECT_TRUE(stats.mean >= 0.90 && stats.mean <= 1.005);
        RT_EXPECT_TRUE(stats.maxVal <= 1.03f);
    }

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("PathTracerGL_WhiteFurnace", { 0u, 0u, true, true }));
}

RT_TEST_CASE(PathTracerGL_DoubleSidedAreaLightBackFaceNEEMatchesNoNEE) {
    auto win = Window::Create(MakeHiddenGLSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    constexpr uint32_t kSize = 64u;
    Scene scene;
    scene.environment.type = EnvironmentType::SolidColor;
    scene.environment.skyHorizonColor = { 0.0f, 0.0f, 0.0f };
    scene.environment.intensity = 0.0f;
    scene.camera.SetViewportSize(kSize, kSize);
    scene.camera.LookAt({ 0.0f, 0.0f, 2.8f }, { 0.0f, -0.5f, 0.0f });

    Material floorMat;
    floorMat.name = "MatteFloor";
    floorMat.albedo = { 0.8f, 0.8f, 0.8f };
    floorMat.roughness = 1.0f;
    floorMat.metallic = 0.0f;
    const uint32_t floorMatIdx = scene.AddMaterial(std::move(floorMat));

    Material lightMat;
    lightMat.name = "DoubleSidedLight";
    lightMat.albedo = { 1.0f, 1.0f, 1.0f };
    lightMat.roughness = 1.0f;
    lightMat.emissionColor = { 1.0f, 1.0f, 1.0f };
    lightMat.emissionStrength = 10.0f;
    lightMat.flags = MaterialFlags::DoubleSided;
    const uint32_t lightMatIdx = scene.AddMaterial(std::move(lightMat));

    Mesh floorMesh = MakeQuadMesh(
        { -2.0f, -1.0f,  2.0f },
        {  2.0f, -1.0f,  2.0f },
        {  2.0f, -1.0f, -2.0f },
        { -2.0f, -1.0f, -2.0f },
        {  0.0f,  1.0f,  0.0f },
        "Floor");
    const uint32_t floorMeshIdx = scene.AddMesh(std::move(floorMesh));
    scene.CreateEntity("Floor", static_cast<int32_t>(floorMeshIdx), static_cast<int32_t>(floorMatIdx));

    // Geometric normal points +Y (away from floor), so floor sees ONLY the back-face
    Mesh lightMesh = MakeQuadMesh(
        { -0.6f, 1.0f,  0.6f },
        {  0.6f, 1.0f,  0.6f },
        {  0.6f, 1.0f, -0.6f },
        { -0.6f, 1.0f, -0.6f },
        {  0.0f, 1.0f,  0.0f },
        "OverheadLight");
    const uint32_t lightMeshIdx = scene.AddMesh(std::move(lightMesh));
    scene.CreateEntity("OverheadLight", static_cast<int32_t>(lightMeshIdx), static_cast<int32_t>(lightMatIdx));

    auto pt = PathTracer::Create(kSize, kSize);
    RT_EXPECT_TRUE(pt.has_value());
    if (!pt) {
        return;
    }
    pt->SyncScene(scene);

    auto measureFloorMean = [&](bool enableNEE, uint32_t frames) -> double {
        PathTracerSettings settings;
        settings.maxBounces = 8u;
        settings.samplesPerFrame = 8u;
        settings.enableRR = true;
        settings.enableNEE = enableNEE;
        settings.enableOrenNayar = true;
        settings.enableDenoiser = false;

        for (uint32_t f = 0u; f < frames; ++f) {
            pt->Render(scene.camera, settings);
        }
        const std::vector<float> hdr = ReadTextureRGBA32F(pt->GetHDRTexture());
        const std::vector<float> normal = ReadTextureRGBA32F(pt->GetNormalGBuffer());
        RT_EXPECT_TRUE(AllFinite(hdr));
        double sum = 0.0;
        size_t count = 0;
        for (size_t i = 0; i < static_cast<size_t>(kSize) * kSize; ++i) {
            if (normal[i * 4u + 3u] > 0.5f && normal[i * 4u + 1u] > 0.9f) {
                sum += (hdr[i * 4u + 0u] + hdr[i * 4u + 1u] + hdr[i * 4u + 2u]) / 3.0;
                ++count;
            }
        }
        RT_EXPECT_TRUE(count > 200u);
        return count > 0 ? (sum / static_cast<double>(count)) : 0.0;
    };

    const double meanNoNEE = measureFloorMean(false, 32u); // 256 spp
    const double meanNEE = measureFloorMean(true, 16u);    // 128 spp
    const double relDiff = std::abs(meanNEE - meanNoNEE) / std::max(meanNoNEE, 1e-6);

    RT_EXPECT_TRUE(meanNoNEE > 0.05);
    RT_EXPECT_TRUE(meanNEE > 0.05);
    RT_EXPECT_TRUE(relDiff < 0.05);

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("PathTracerGL_DoubleSidedLight", { 0u, 0u, true, true }));
}

RT_TEST_CASE(PathTracerGL_RoughGlassSmallBacklightNEEMatchesNoNEE) {
    auto win = Window::Create(MakeHiddenGLSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    constexpr uint32_t kSize = 64u;
    Scene scene;
    scene.environment.type = EnvironmentType::SolidColor;
    scene.environment.skyHorizonColor = { 0.0f, 0.0f, 0.0f };
    scene.environment.intensity = 0.0f;
    scene.camera.SetViewportSize(kSize, kSize);
    scene.camera.LookAt({ 0.0f, 0.0f, 2.5f }, { 0.0f, 0.0f, 0.0f });

    Material roughGlassMat;
    roughGlassMat.name = "RoughGlass";
    roughGlassMat.albedo = { 1.0f, 1.0f, 1.0f };
    roughGlassMat.roughness = 0.35f;
    roughGlassMat.metallic = 0.0f;
    roughGlassMat.ior = 1.5f;
    roughGlassMat.transmission = 1.0f;
    const uint32_t glassMatIdx = scene.AddMaterial(std::move(roughGlassMat));

    Material lightMat;
    lightMat.name = "SmallBacklight";
    lightMat.albedo = { 1.0f, 1.0f, 1.0f };
    lightMat.roughness = 1.0f;
    lightMat.emissionColor = { 1.0f, 1.0f, 1.0f };
    lightMat.emissionStrength = 50.0f;
    const uint32_t lightMatIdx = scene.AddMaterial(std::move(lightMat));

    Mesh sphere = Mesh::CreateUVSphere(0.8f, 32u, 48u, "RoughGlassSphere");
    const uint32_t sphereMeshIdx = scene.AddMesh(std::move(sphere));
    scene.CreateEntity("RoughGlassSphere", static_cast<int32_t>(sphereMeshIdx), static_cast<int32_t>(glassMatIdx));

    Mesh lightMesh = MakeQuadMesh(
        { -0.2f, -0.2f, -2.5f },
        {  0.2f, -0.2f, -2.5f },
        {  0.2f,  0.2f, -2.5f },
        { -0.2f,  0.2f, -2.5f },
        {  0.0f,  0.0f,  1.0f },
        "Backlight");
    const uint32_t lightMeshIdx = scene.AddMesh(std::move(lightMesh));
    scene.CreateEntity("Backlight", static_cast<int32_t>(lightMeshIdx), static_cast<int32_t>(lightMatIdx));

    auto pt = PathTracer::Create(kSize, kSize);
    RT_EXPECT_TRUE(pt.has_value());
    if (!pt) {
        return;
    }
    pt->SyncScene(scene);

    auto measureSphereMean = [&](bool enableNEE, uint32_t frames) -> double {
        PathTracerSettings settings;
        settings.maxBounces = 8u;
        settings.samplesPerFrame = 8u;
        settings.enableRR = true;
        settings.enableNEE = enableNEE;
        settings.enableOrenNayar = true;
        settings.enableDenoiser = false;

        for (uint32_t f = 0u; f < frames; ++f) {
            pt->Render(scene.camera, settings);
        }
        const std::vector<float> hdr = ReadTextureRGBA32F(pt->GetHDRTexture());
        const std::vector<float> normal = ReadTextureRGBA32F(pt->GetNormalGBuffer());
        RT_EXPECT_TRUE(AllFinite(hdr));
        const GeomLuminanceStats stats = ComputeGeomLuminanceStats(hdr, normal);
        RT_EXPECT_TRUE(stats.count > 200u);
        return stats.mean;
    };

    const double meanNoNEE = measureSphereMean(false, 32u); // 256 spp
    const double meanNEE = measureSphereMean(true, 16u);    // 128 spp
    const double relDiff = std::abs(meanNEE - meanNoNEE) / std::max(meanNoNEE, 1e-6);

    RT_EXPECT_TRUE(meanNoNEE > 1.0);
    RT_EXPECT_TRUE(meanNEE > 1.0);
    RT_EXPECT_TRUE(relDiff < 0.05);

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("PathTracerGL_RoughGlass", { 0u, 0u, true, true }));
}

RT_TEST_CASE(PathTracerGL_PartialSmoothGlassNEEMatchesNoNEE) {
    auto win = Window::Create(MakeHiddenGLSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    constexpr uint32_t kSize = 64u;
    Scene scene;
    scene.environment.type = EnvironmentType::SolidColor;
    scene.environment.skyHorizonColor = { 0.0f, 0.0f, 0.0f };
    scene.environment.intensity = 0.0f;
    scene.camera.SetViewportSize(kSize, kSize);
    scene.camera.LookAt({ 0.0f, 0.0f, 2.5f }, { 0.0f, 0.0f, 0.0f });

    Material partialGlassMat;
    partialGlassMat.name = "PartialSmoothGlass";
    partialGlassMat.albedo = { 0.9f, 0.9f, 0.9f };
    partialGlassMat.roughness = 0.01f;
    partialGlassMat.metallic = 0.0f;
    partialGlassMat.ior = 1.5f;
    partialGlassMat.transmission = 0.7f;
    const uint32_t glassMatIdx = scene.AddMaterial(std::move(partialGlassMat));

    Material backLightMat;
    backLightMat.name = "Backlight";
    backLightMat.albedo = { 1.0f, 1.0f, 1.0f };
    backLightMat.roughness = 1.0f;
    backLightMat.emissionColor = { 1.0f, 1.0f, 1.0f };
    backLightMat.emissionStrength = 40.0f;
    const uint32_t backLightMatIdx = scene.AddMaterial(std::move(backLightMat));

    Material keyLightMat;
    keyLightMat.name = "KeyLight";
    keyLightMat.albedo = { 1.0f, 1.0f, 1.0f };
    keyLightMat.roughness = 1.0f;
    keyLightMat.emissionColor = { 1.0f, 0.95f, 0.9f };
    keyLightMat.emissionStrength = 30.0f;
    const uint32_t keyLightMatIdx = scene.AddMaterial(std::move(keyLightMat));

    Mesh sphere = Mesh::CreateUVSphere(0.8f, 32u, 48u, "PartialGlassSphere");
    const uint32_t sphereMeshIdx = scene.AddMesh(std::move(sphere));
    scene.CreateEntity("PartialGlassSphere", static_cast<int32_t>(sphereMeshIdx), static_cast<int32_t>(glassMatIdx));

    Mesh backLight = MakeQuadMesh(
        { -0.25f, -0.25f, -2.5f },
        {  0.25f, -0.25f, -2.5f },
        {  0.25f,  0.25f, -2.5f },
        { -0.25f,  0.25f, -2.5f },
        {  0.0f,   0.0f,   1.0f },
        "Backlight");
    const uint32_t backLightMeshIdx = scene.AddMesh(std::move(backLight));
    scene.CreateEntity("Backlight", static_cast<int32_t>(backLightMeshIdx), static_cast<int32_t>(backLightMatIdx));

    // Front-top key light outside camera FOV (y=2.2, z=1.5), shining down onto sphere's 30% opaque lobe
    Mesh keyLight = MakeQuadMesh(
        { -0.6f, 2.2f, 1.8f },
        {  0.6f, 2.2f, 1.8f },
        {  0.6f, 2.2f, 0.6f },
        { -0.6f, 2.2f, 0.6f },
        {  0.0f, -1.0f, 0.0f },
        "KeyLight");
    const uint32_t keyLightMeshIdx = scene.AddMesh(std::move(keyLight));
    scene.CreateEntity("KeyLight", static_cast<int32_t>(keyLightMeshIdx), static_cast<int32_t>(keyLightMatIdx));

    auto pt = PathTracer::Create(kSize, kSize);
    RT_EXPECT_TRUE(pt.has_value());
    if (!pt) {
        return;
    }
    pt->SyncScene(scene);

    auto measureSphereMean = [&](bool enableNEE, uint32_t frames) -> double {
        PathTracerSettings settings;
        settings.maxBounces = 8u;
        settings.samplesPerFrame = 8u;
        settings.enableRR = true;
        settings.enableNEE = enableNEE;
        settings.enableOrenNayar = true;
        settings.enableDenoiser = false;

        for (uint32_t f = 0u; f < frames; ++f) {
            pt->Render(scene.camera, settings);
        }
        const std::vector<float> hdr = ReadTextureRGBA32F(pt->GetHDRTexture());
        const std::vector<float> normal = ReadTextureRGBA32F(pt->GetNormalGBuffer());
        RT_EXPECT_TRUE(AllFinite(hdr));
        const GeomLuminanceStats stats = ComputeGeomLuminanceStats(hdr, normal);
        RT_EXPECT_TRUE(stats.count > 200u);
        return stats.mean;
    };

    const double meanNoNEE = measureSphereMean(false, 32u); // 256 spp
    const double meanNEE = measureSphereMean(true, 16u);    // 128 spp
    const double relDiff = std::abs(meanNEE - meanNoNEE) / std::max(meanNoNEE, 1e-6);

    RT_EXPECT_TRUE(meanNoNEE > 0.5);
    RT_EXPECT_TRUE(meanNEE > 0.5);
    RT_EXPECT_TRUE(relDiff < 0.05);

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("PathTracerGL_PartialSmoothGlass", { 0u, 0u, true, true }));
}
