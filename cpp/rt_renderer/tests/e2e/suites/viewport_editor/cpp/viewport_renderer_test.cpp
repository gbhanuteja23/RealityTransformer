// Viewport & Editor E2E C++ Interface Contract Tests — Features F16, F17, F18
// Built iff TARGET RealityTransformerRenderer (M4) and M1-M3 libs exist.

#include "e2e_gl_helpers.hpp"

#include "core/Window.h"
#include "pathtracer/GPULayoutVerifier.h"
#include "pathtracer/PathTracer.h"
#include "renderer/DisplayPass.h"
#include "renderer/RasterPreviewPass.h"
#include "renderer/ViewportRenderer.h"
#include "rhi/Framebuffer.h"
#include "rhi/GLCheck.h"
#include "rhi/Shader.h"
#include "rhi/Texture2D.h"
#include "scene/BuiltinScenes.h"
#include "scene/Mesh.h"
#include "scene/Scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace RealityTransformer;

struct CliArgs {
    std::string caseId;
    fs::path outDir;
    fs::path shadersDir;
    fs::path assetsDir;
};

CliArgs ParseArgs(int argc, char** argv) {
    CliArgs args;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--case") {
            args.caseId = argv[++i];
        } else if (key == "--out-dir") {
            args.outDir = argv[++i];
        } else if (key == "--shaders-dir") {
            args.shadersDir = argv[++i];
        } else if (key == "--assets-dir") {
            args.assetsDir = argv[++i];
        }
    }
    if (args.outDir.empty()) {
        args.outDir = fs::temp_directory_path() / "rt_e2e_ve_renderer";
    }
    if (args.shadersDir.empty()) {
        args.shadersDir = fs::path(REALITY_SHADERS_DIR);
    }
    if (args.assetsDir.empty()) {
        args.assetsDir = fs::path(REALITY_ASSETS_DIR);
    }
    std::error_code ec;
    fs::create_directories(args.outDir, ec);
    return args;
}

std::optional<Window> CreateHiddenGL46Window(const char* title = "E2E_ViewportRenderer") {
    WindowSpec spec;
    spec.width = 320;
    spec.height = 240;
    spec.title = title;
    spec.visible = false;
    spec.vsync = false;
    spec.debugContext = true;
    return Window::Create(spec);
}

std::vector<uint8_t> ReadTextureRGBA8TopDown(uint32_t texId, int width, int height) {
    if (texId == 0 || width <= 0 || height <= 0) {
        return {};
    }
    const size_t totalBytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    std::vector<uint8_t> bottomUp(totalBytes, 0u);
    glGetTextureImage(
        texId,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        static_cast<GLsizei>(bottomUp.size()),
        bottomUp.data());

    std::vector<uint8_t> topDown(totalBytes, 0u);
    const size_t rowBytes = static_cast<size_t>(width) * 4u;
    for (int y = 0; y < height; ++y) {
        const int srcY = height - 1 - y;
        std::copy_n(
            bottomUp.data() + static_cast<size_t>(srcY) * rowBytes,
            rowBytes,
            topDown.data() + static_cast<size_t>(y) * rowBytes);
    }
    return topDown;
}

bool ExportTexturePPM(const fs::path& path, uint32_t texId, int width, int height) {
    const auto topDown = ReadTextureRGBA8TopDown(texId, width, height);
    if (topDown.empty()) {
        return false;
    }
    return E2E::WritePPM_RGBA8(path.string(), width, height, topDown);
}

bool ExportTexturePFM(const fs::path& path, uint32_t texId, int width, int height) {
    if (texId == 0 || width <= 0 || height <= 0) {
        return false;
    }
    const auto pixels = E2E::ReadTextureRGBA32F(texId, width, height);
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        return false;
    }
    out << "PF\n" << width << " " << height << "\n-1.0\n";
    // OpenGL glGetTextureImage returns bottom-to-top rows, matching PFM bottom-to-top layout.
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
            const float rgb[3] = { pixels[idx], pixels[idx + 1], pixels[idx + 2] };
            out.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
        }
    }
    return static_cast<bool>(out);
}

bool HasNonFinite(const std::vector<float>& buf) {
    for (float v : buf) {
        if (!std::isfinite(v)) {
            return true;
        }
    }
    return false;
}

Mesh MakeColoredQuadMesh(float halfSize, float zOffset) {
    Mesh m;
    const glm::vec3 n(0.0f, 0.0f, 1.0f);
    m.vertices = {
        { { -halfSize, -halfSize, zOffset }, n, { 0.0f, 0.0f } },
        { {  halfSize, -halfSize, zOffset }, n, { 1.0f, 0.0f } },
        { {  halfSize,  halfSize, zOffset }, n, { 1.0f, 1.0f } },
        { { -halfSize,  halfSize, zOffset }, n, { 0.0f, 1.0f } },
    };
    m.indices = { 0u, 1u, 2u, 0u, 2u, 3u };
    m.ComputeBounds();
    return m;
}

// ---------------------------------------------------------------------------
// Feature F16 — Raster Preview Pipeline
// ---------------------------------------------------------------------------

int Run_F16_T1_01(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F16_T1_01");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;
    scene.camera.SetViewportSize(128u, 128u);

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    PathTracerSettings settings;
    vr->Render(scene, RenderMode::RasterPBR, settings);

    if (!ExportTexturePPM(args.outDir / "f16_t1_01.ppm", vr->GetDisplayTextureID(), 128, 128)) {
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F16_T1_01", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F16_T1_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F16_T1_02");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;
    scene.camera.SetViewportSize(128u, 128u);
    scene.UpdateTransforms();

    auto raster = RasterPreviewPass::Create(128u, 128u, args.shadersDir);
    auto display = DisplayPass::Create(128u, 128u, args.shadersDir);
    if (!raster || !raster->IsValid() || !display || !display->IsValid()) return 1;

    // Solid RasterPBR
    raster->Render(scene, false);
    display->Render(raster->GetOutputTexture(), DisplayMode::ToneMapped);
    if (!ExportTexturePPM(args.outDir / "f16_t1_02_pbr.ppm", display->GetOutputTexture().GetID(), 128, 128)) {
        return 1;
    }

    // Wireframe preview
    raster->Render(scene, true);
    display->Render(raster->GetOutputTexture(), DisplayMode::ToneMapped);
    if (!ExportTexturePPM(args.outDir / "f16_t1_02_wire.ppm", display->GetOutputTexture().GetID(), 128, 128)) {
        return 1;
    }

    // Background-only sky reference
    Scene emptyScene;
    emptyScene.camera = scene.camera;
    emptyScene.environment = scene.environment;
    raster->Render(emptyScene, false);
    display->Render(raster->GetOutputTexture(), DisplayMode::ToneMapped);
    if (!ExportTexturePPM(args.outDir / "f16_t1_02_bg.ppm", display->GetOutputTexture().GetID(), 128, 128)) {
        return 1;
    }

    return GLCheck::VerifyCleanGLState("F16_T1_02", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F16_T1_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F16_T1_03");
    if (!win) return 1;

    Scene scene;
    scene.camera.SetViewportSize(128u, 128u);
    scene.camera.LookAt({ 0.0f, 1.0f, 3.0f }, { 0.0f, 1.0f, 0.0f });
    scene.environment.type = EnvironmentType::ProceduralSky;
    scene.environment.skyZenithColor = { 0.10f, 0.20f, 0.80f };
    scene.environment.skyHorizonColor = { 0.80f, 0.85f, 0.95f };
    scene.environment.intensity = 1.0f;

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    vr->Render(scene, RenderMode::RasterPBR, {});
    if (!ExportTexturePPM(args.outDir / "f16_t1_03_sky.ppm", vr->GetDisplayTextureID(), 128, 128)) {
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F16_T1_03", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F16_T1_04(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F16_T1_04");
    if (!win) return 1;

    const fs::path rasterDir = args.shadersDir / "raster";
    std::string err;
    auto pbr = Shader::CreateFromFiles(
        rasterDir / "pbr_preview.vert",
        rasterDir / "pbr_preview.frag",
        {},
        &err);
    if (!pbr || !pbr->IsValid()) {
        std::cerr << "pbr_preview compile/link failed: " << err << "\n";
        return 1;
    }
    auto sky = Shader::CreateFromFiles(
        rasterDir / "sky_gradient.vert",
        rasterDir / "sky_gradient.frag",
        {},
        &err);
    if (!sky || !sky->IsValid()) {
        std::cerr << "sky_gradient compile/link failed: " << err << "\n";
        return 1;
    }
    auto wire = Shader::CreateFromFiles(
        rasterDir / "pbr_preview.vert",
        rasterDir / "wireframe.frag",
        {},
        &err);
    if (!wire || !wire->IsValid()) {
        std::cerr << "wireframe compile/link failed: " << err << "\n";
        return 1;
    }

    if (!GPULayoutVerifier::VerifyUBOProgram(pbr->GetID())) {
        std::cerr << "GPULayoutVerifier::VerifyUBOProgram failed on pbr_preview\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F16_T1_04", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F16_T1_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F16_T1_05");
    if (!win) return 1;

    Scene scene;
    scene.camera.SetViewportSize(128u, 128u);
    scene.camera.LookAt({ 0.0f, 0.0f, 3.0f }, { 0.0f, 0.0f, 0.0f });
    scene.environment.type = EnvironmentType::SolidColor;
    scene.environment.skyHorizonColor = { 0.05f, 0.05f, 0.05f };

    Material redMat;
    redMat.name = "NearRed";
    redMat.albedo = { 0.9f, 0.1f, 0.1f };
    redMat.metallic = 0.0f;
    redMat.roughness = 0.4f;
    redMat.emissionColor = { 0.9f, 0.1f, 0.1f };
    redMat.emissionStrength = 1.0f;

    Material blueMat;
    blueMat.name = "FarBlue";
    blueMat.albedo = { 0.1f, 0.1f, 0.9f };
    blueMat.metallic = 0.8f;
    blueMat.roughness = 0.2f;
    blueMat.emissionColor = { 0.1f, 0.1f, 0.9f };
    blueMat.emissionStrength = 1.0f;

    const uint32_t redMatIdx = scene.AddMaterial(redMat);
    const uint32_t blueMatIdx = scene.AddMaterial(blueMat);
    const uint32_t quadMeshIdx = scene.AddMesh(MakeColoredQuadMesh(1.2f, 0.0f));

    const uint32_t redEnt = scene.CreateEntity("RedQuad", static_cast<int32_t>(quadMeshIdx), static_cast<int32_t>(redMatIdx));
    const uint32_t blueEnt = scene.CreateEntity("BlueQuad", static_cast<int32_t>(quadMeshIdx), static_cast<int32_t>(blueMatIdx));
    scene.entities[redEnt].transform.SetPosition({ 0.0f, 0.0f, 0.5f });
    scene.entities[blueEnt].transform.SetPosition({ 0.0f, 0.0f, -0.5f });
    scene.UpdateTransforms();

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    vr->Render(scene, RenderMode::RasterPBR, {});
    if (!ExportTexturePPM(args.outDir / "f16_t1_05_near_red.ppm", vr->GetDisplayTextureID(), 128, 128)) {
        return 1;
    }

    // Move red quad behind blue quad and re-render
    scene.entities[redEnt].transform.SetPosition({ 0.0f, 0.0f, -1.5f });
    scene.UpdateTransforms();
    vr->Render(scene, RenderMode::RasterPBR, {});
    if (!ExportTexturePPM(args.outDir / "f16_t1_05_near_blue.ppm", vr->GetDisplayTextureID(), 128, 128)) {
        return 1;
    }

    return GLCheck::VerifyCleanGLState("F16_T1_05", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F16_T2_01(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F16_T2_01");
    if (!win) return 1;

    Scene emptyScene;
    emptyScene.camera.SetViewportSize(128u, 128u);

    auto raster = RasterPreviewPass::Create(128u, 128u, args.shadersDir);
    auto display = DisplayPass::Create(128u, 128u, args.shadersDir);
    if (!raster || !raster->IsValid() || !display || !display->IsValid()) return 1;

    raster->Render(emptyScene, false);
    if (HasNonFinite(E2E::ReadTextureRGBA32F(raster->GetOutputTexture().GetID(), 128, 128))) return 1;
    display->Render(raster->GetOutputTexture(), DisplayMode::ToneMapped);
    if (!ExportTexturePPM(args.outDir / "f16_t2_01_pbr.ppm", display->GetOutputTexture().GetID(), 128, 128)) return 1;

    raster->Render(emptyScene, true);
    if (HasNonFinite(E2E::ReadTextureRGBA32F(raster->GetOutputTexture().GetID(), 128, 128))) return 1;
    display->Render(raster->GetOutputTexture(), DisplayMode::ToneMapped);
    if (!ExportTexturePPM(args.outDir / "f16_t2_01_wire.ppm", display->GetOutputTexture().GetID(), 128, 128)) return 1;

    return GLCheck::VerifyCleanGLState("F16_T2_01", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F16_T2_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F16_T2_02");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;

    auto raster = RasterPreviewPass::Create(128u, 128u, args.shadersDir);
    if (!raster || !raster->IsValid()) return 1;

    raster->Resize(0u, 0u);
    scene.camera.SetViewportSize(0u, 0u);
    raster->Render(scene, false);
    if (!GLCheck::VerifyCleanGLState("F16_T2_02_0x0", { 0u, 0u, true, true })) return 1;

    raster->Resize(1u, 1u);
    scene.camera.SetViewportSize(1u, 1u);
    raster->Render(scene, false);
    if (HasNonFinite(E2E::ReadTextureRGBA32F(raster->GetOutputTexture().GetID(), 1, 1))) return 1;
    if (!GLCheck::VerifyCleanGLState("F16_T2_02_1x1", { 0u, 0u, true, true })) return 1;

    raster->Resize(1024u, 4u);
    scene.camera.SetViewportSize(1024u, 4u);
    raster->Render(scene, false);
    if (HasNonFinite(E2E::ReadTextureRGBA32F(raster->GetOutputTexture().GetID(), 1024, 4))) return 1;
    return GLCheck::VerifyCleanGLState("F16_T2_02_1024x4", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F16_T2_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F16_T2_03");
    if (!win) return 1;

    Scene scene;
    scene.camera.SetViewportSize(128u, 128u);
    scene.camera.LookAt({ 0.0f, 0.0f, 3.0f }, { 0.0f, 0.0f, 0.0f });

    Material magenta;
    magenta.name = "HiddenMagenta";
    magenta.albedo = { 1.0f, 0.0f, 1.0f };
    magenta.emissionColor = { 1.0f, 0.0f, 1.0f };
    magenta.emissionStrength = 2.0f;
    const uint32_t magIdx = scene.AddMaterial(magenta);
    const uint32_t quadIdx = scene.AddMesh(MakeColoredQuadMesh(1.5f, 0.0f));

    const uint32_t hiddenEnt = scene.CreateEntity("Hidden", static_cast<int32_t>(quadIdx), static_cast<int32_t>(magIdx));
    scene.entities[hiddenEnt].visible = false;

    scene.CreateEntity("InvalidMatNeg", static_cast<int32_t>(quadIdx), -1);
    scene.CreateEntity("InvalidMatOOB", static_cast<int32_t>(quadIdx), 999);
    scene.CreateEntity("InvalidMeshNeg", -1, static_cast<int32_t>(magIdx));
    scene.UpdateTransforms();

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    vr->Render(scene, RenderMode::RasterPBR, {});
    if (!ExportTexturePPM(args.outDir / "f16_t2_03.ppm", vr->GetDisplayTextureID(), 128, 128)) return 1;

    return GLCheck::VerifyCleanGLState("F16_T2_03", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F16_T2_04(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F16_T2_04");
    if (!win) return 1;

    Scene scene;
    scene.camera.SetViewportSize(128u, 128u);
    scene.camera.LookAt({ 0.0f, 0.0f, 3.0f }, { 0.0f, 0.0f, 0.0f });

    Material extremeMat;
    extremeMat.name = "Extreme";
    extremeMat.albedo = { 0.5f, 0.7f, 0.9f };
    extremeMat.roughness = -0.5f;
    extremeMat.metallic = 2.0f;
    const uint32_t matIdx = scene.AddMaterial(extremeMat);

    Mesh degenMesh;
    degenMesh.vertices = {
        { { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f } },
        { { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f } },
        { { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f } },
    };
    degenMesh.indices = { 0u, 1u, 2u };
    degenMesh.ComputeBounds();
    const uint32_t degenIdx = scene.AddMesh(std::move(degenMesh));
    const uint32_t quadIdx = scene.AddMesh(MakeColoredQuadMesh(0.8f, 0.0f));

    scene.CreateEntity("Degenerate", static_cast<int32_t>(degenIdx), static_cast<int32_t>(matIdx));
    scene.CreateEntity("ExtremeQuad", static_cast<int32_t>(quadIdx), static_cast<int32_t>(matIdx));
    scene.UpdateTransforms();

    auto raster = RasterPreviewPass::Create(128u, 128u, args.shadersDir);
    if (!raster || !raster->IsValid()) return 1;
    raster->Render(scene, false);

    if (HasNonFinite(E2E::ReadTextureRGBA32F(raster->GetOutputTexture().GetID(), 128, 128))) return 1;
    if (!ExportTexturePFM(args.outDir / "f16_t2_04.pfm", raster->GetOutputTexture().GetID(), 128, 128)) return 1;

    return GLCheck::VerifyCleanGLState("F16_T2_04", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F16_T2_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F16_T2_05");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;

    auto vr = ViewportRenderer::Create(640u, 360u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    const std::array<std::pair<uint32_t, uint32_t>, 10> sizes = {{
        { 640u, 360u }, { 128u, 128u }, { 0u, 0u }, { 256u, 144u }, { 1u, 1u },
        { 320u, 240u }, { 0u, 200u }, { 400u, 300u }, { 0u, 0u }, { 512u, 288u },
    }};

    for (const auto& [w, h] : sizes) {
        vr->Resize(w, h);
        scene.camera.SetViewportSize(w, h);
        vr->Render(scene, RenderMode::RasterPBR, {});
        if (!GLCheck::VerifyCleanGLState("F16_T2_05_step", { 0u, 0u, true, true })) {
            return 1;
        }
    }

    GLint w = 0;
    GLint h = 0;
    glGetTextureLevelParameteriv(vr->GetDisplayTextureID(), 0, GL_TEXTURE_WIDTH, &w);
    glGetTextureLevelParameteriv(vr->GetDisplayTextureID(), 0, GL_TEXTURE_HEIGHT, &h);
    if (w != 512 || h != 288) {
        std::cerr << "Final display texture size mismatch: " << w << "x" << h << "\n";
        return 1;
    }

    if (!ExportTexturePPM(args.outDir / "f16_t2_05.ppm", vr->GetDisplayTextureID(), 512, 288)) return 1;
    if (!E2E::AssertCleanGLState("F16_T2_05_final")) return 1;
    return GLCheck::VerifyCleanGLState("F16_T2_05_final", { 0u, 0u, true, true }) ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Feature F17 — Final Display & Debug Pass
// ---------------------------------------------------------------------------

int Run_F17_T1_01(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F17_T1_01");
    if (!win) return 1;

    constexpr int W = 160;
    constexpr int H = 32;
    const std::array<float, 5> steps = { 0.05f, 0.25f, 1.0f, 4.0f, 16.0f };
    std::vector<float> hdr(static_cast<size_t>(W) * static_cast<size_t>(H) * 4u, 1.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float val = steps[static_cast<size_t>(x / 32)];
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 4u;
            hdr[idx] = val;
            hdr[idx + 1] = val;
            hdr[idx + 2] = val;
            hdr[idx + 3] = 1.0f;
        }
    }

    TextureSpec spec;
    spec.width = W;
    spec.height = H;
    spec.format = TextureFormat::RGBA32F;
    spec.minFilter = TextureFilter::Nearest;
    spec.magFilter = TextureFilter::Nearest;
    auto hdrTex = Texture2D::Create(spec, hdr.data());
    auto display = DisplayPass::Create(W, H, args.shadersDir);
    if (!hdrTex || !display || !display->IsValid()) return 1;

    display->Render(*hdrTex, DisplayMode::ToneMapped);
    if (!ExportTexturePPM(args.outDir / "f17_t1_01.ppm", display->GetOutputTexture().GetID(), W, H)) return 1;
    return GLCheck::VerifyCleanGLState("F17_T1_01", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F17_T1_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F17_T1_02");
    if (!win) return 1;

    constexpr int W = 32;
    constexpr int H = 32;
    std::vector<float> hdr(static_cast<size_t>(W) * static_cast<size_t>(H) * 4u);
    for (size_t i = 0; i < static_cast<size_t>(W * H); ++i) {
        hdr[i * 4 + 0] = 0.214f;
        hdr[i * 4 + 1] = 0.214f;
        hdr[i * 4 + 2] = 0.214f;
        hdr[i * 4 + 3] = 1.0f;
    }

    TextureSpec spec;
    spec.width = W;
    spec.height = H;
    spec.format = TextureFormat::RGBA32F;
    spec.minFilter = TextureFilter::Nearest;
    spec.magFilter = TextureFilter::Nearest;
    auto hdrTex = Texture2D::Create(spec, hdr.data());
    auto display = DisplayPass::Create(W, H, args.shadersDir);
    if (!hdrTex || !display || !display->IsValid()) return 1;

    display->Render(*hdrTex, DisplayMode::ToneMapped);
    if (!ExportTexturePPM(args.outDir / "f17_t1_02.ppm", display->GetOutputTexture().GetID(), W, H)) return 1;
    return GLCheck::VerifyCleanGLState("F17_T1_02", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F17_T1_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F17_T1_03");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;
    scene.camera.SetViewportSize(128u, 128u);

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    vr->Render(scene, RenderMode::AlbedoBuffer, {});
    if (!ExportTexturePPM(args.outDir / "f17_t1_03.ppm", vr->GetDisplayTextureID(), 128, 128)) return 1;
    return GLCheck::VerifyCleanGLState("F17_T1_03", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F17_T1_04(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F17_T1_04");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;
    scene.camera.SetViewportSize(128u, 128u);

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    vr->Render(scene, RenderMode::NormalBuffer, {});
    if (!ExportTexturePPM(args.outDir / "f17_t1_04.ppm", vr->GetDisplayTextureID(), 128, 128)) return 1;
    return GLCheck::VerifyCleanGLState("F17_T1_04", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F17_T1_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F17_T1_05");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadPBRShowcase(scene, args.assetsDir)) return 1;
    scene.camera.SetViewportSize(128u, 128u);

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    vr->Render(scene, RenderMode::BVHHeatmap, {});
    if (!ExportTexturePPM(args.outDir / "f17_t1_05.ppm", vr->GetDisplayTextureID(), 128, 128)) return 1;
    return GLCheck::VerifyCleanGLState("F17_T1_05", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F17_T2_01(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F17_T2_01");
    if (!win) return 1;

    constexpr int W = 64;
    constexpr int H = 64;
    const float qNan = std::numeric_limits<float>::quiet_NaN();
    const float pInf = std::numeric_limits<float>::infinity();
    const float nInf = -std::numeric_limits<float>::infinity();

    std::vector<float> hdr(static_cast<size_t>(W) * static_cast<size_t>(H) * 4u, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 4u;
            // Note: OpenGL bottom-to-top, so top-left in top-down view is y >= H/2.
            if (y >= H / 2 && x < W / 2) {
                hdr[idx] = qNan; hdr[idx + 1] = qNan; hdr[idx + 2] = qNan;
            } else if (y >= H / 2 && x >= W / 2) {
                hdr[idx] = pInf; hdr[idx + 1] = pInf; hdr[idx + 2] = pInf;
            } else if (y < H / 2 && x < W / 2) {
                hdr[idx] = nInf; hdr[idx + 1] = nInf; hdr[idx + 2] = nInf;
            } else {
                hdr[idx] = -5.0f; hdr[idx + 1] = -1.0f; hdr[idx + 2] = 0.5f;
            }
            hdr[idx + 3] = 1.0f;
        }
    }

    TextureSpec spec;
    spec.width = W;
    spec.height = H;
    spec.format = TextureFormat::RGBA32F;
    spec.minFilter = TextureFilter::Nearest;
    spec.magFilter = TextureFilter::Nearest;
    auto hdrTex = Texture2D::Create(spec, hdr.data());
    auto display = DisplayPass::Create(W, H, args.shadersDir);
    if (!hdrTex || !display || !display->IsValid()) return 1;

    display->Render(*hdrTex, DisplayMode::ToneMapped);
    if (!ExportTexturePPM(args.outDir / "f17_t2_01.ppm", display->GetOutputTexture().GetID(), W, H)) return 1;
    return GLCheck::VerifyCleanGLState("F17_T2_01", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F17_T2_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F17_T2_02");
    if (!win) return 1;

    constexpr int W = 128;
    constexpr int H = 32;
    const std::array<float, 4> vals = { 0.0f, 1e-6f, 1e2f, 1e4f };
    std::vector<float> hdr(static_cast<size_t>(W) * static_cast<size_t>(H) * 4u, 1.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float v = vals[static_cast<size_t>(x / 32)];
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 4u;
            hdr[idx] = v; hdr[idx + 1] = v; hdr[idx + 2] = v; hdr[idx + 3] = 1.0f;
        }
    }

    TextureSpec spec;
    spec.width = W;
    spec.height = H;
    spec.format = TextureFormat::RGBA32F;
    spec.minFilter = TextureFilter::Nearest;
    spec.magFilter = TextureFilter::Nearest;
    auto hdrTex = Texture2D::Create(spec, hdr.data());
    auto display = DisplayPass::Create(W, H, args.shadersDir);
    if (!hdrTex || !display || !display->IsValid()) return 1;

    display->Render(*hdrTex, DisplayMode::ToneMapped);
    if (!ExportTexturePPM(args.outDir / "f17_t2_02.ppm", display->GetOutputTexture().GetID(), W, H)) return 1;
    return GLCheck::VerifyCleanGLState("F17_T2_02", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F17_T2_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F17_T2_03");
    if (!win) return 1;

    auto display = DisplayPass::Create(64u, 64u, args.shadersDir);
    if (!display || !display->IsValid()) return 1;

    Texture2D invalidTex;
    display->Render(invalidTex, DisplayMode::ToneMapped);
    if (!GLCheck::VerifyCleanGLState("F17_T2_03_invalid_tex", { 0u, 0u, true, true })) return 1;

    display->Resize(0u, 0u);
    display->Render(invalidTex, DisplayMode::ToneMapped);
    return GLCheck::VerifyCleanGLState("F17_T2_03_0x0", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F17_T2_04(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F17_T2_04");
    if (!win) return 1;

    const fs::path postDir = args.shadersDir / "post";
    std::string err;
    auto sh = Shader::CreateFromFiles(
        postDir / "fullscreen.vert",
        postDir / "display_tonemap.frag",
        {},
        &err);
    if (!sh || !sh->IsValid()) {
        std::cerr << "Post shader compile/link failed: " << err << "\n";
        return 1;
    }

    auto tex = Texture2D::Create(32u, 32u, TextureFormat::RGBA32F, TextureFilter::Linear);
    auto display = DisplayPass::Create(32u, 32u, args.shadersDir);
    if (!tex || !display || !display->IsValid()) return 1;
    display->Render(*tex, DisplayMode::ToneMapped);

    return GLCheck::VerifyCleanGLState("F17_T2_04", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F17_T2_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F17_T2_05");
    if (!win) return 1;

    constexpr int W = 64;
    constexpr int H = 64;
    std::vector<float> hdr(static_cast<size_t>(W) * static_cast<size_t>(H) * 4u, 0.5f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 4u;
            hdr[idx] = static_cast<float>(x) / static_cast<float>(W - 1);
            hdr[idx + 1] = static_cast<float>(y) / static_cast<float>(H - 1);
            hdr[idx + 2] = 0.4f;
            hdr[idx + 3] = 1.0f;
        }
    }

    TextureSpec spec;
    spec.width = W;
    spec.height = H;
    spec.format = TextureFormat::RGBA32F;
    spec.minFilter = TextureFilter::Linear;
    spec.magFilter = TextureFilter::Linear;
    auto hdrTex = Texture2D::Create(spec, hdr.data());
    auto display = DisplayPass::Create(W, H, args.shadersDir);
    if (!hdrTex || !display || !display->IsValid()) return 1;

    display->Render(*hdrTex, static_cast<DisplayMode>(99));
    if (!GLCheck::VerifyCleanGLState("F17_T2_05_99", { 0u, 0u, true, true })) return 1;
    display->Render(*hdrTex, static_cast<DisplayMode>(-1));
    if (!ExportTexturePPM(args.outDir / "f17_t2_05.ppm", display->GetOutputTexture().GetID(), W, H)) return 1;
    return GLCheck::VerifyCleanGLState("F17_T2_05_neg1", { 0u, 0u, true, true }) ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Feature F18 — Dual-Backend ViewportRenderer
// ---------------------------------------------------------------------------

int Run_F18_T1_01(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F18_T1_01");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;
    scene.camera.SetViewportSize(128u, 128u);

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    PathTracerSettings ptSettings;
    ptSettings.samplesPerFrame = 2u;
    ptSettings.maxBounces = 4u;

    const std::array<std::pair<RenderMode, const char*>, 5> modes = {{
        { RenderMode::PathTraced, "f18_t1_01_pathtraced.ppm" },
        { RenderMode::RasterPBR, "f18_t1_01_rasterpbr.ppm" },
        { RenderMode::AlbedoBuffer, "f18_t1_01_albedo.ppm" },
        { RenderMode::NormalBuffer, "f18_t1_01_normal.ppm" },
        { RenderMode::BVHHeatmap, "f18_t1_01_heatmap.ppm" },
    }};

    for (const auto& [mode, filename] : modes) {
        vr->Render(scene, mode, ptSettings);
        if (!ExportTexturePPM(args.outDir / filename, vr->GetDisplayTextureID(), 128, 128)) return 1;
    }
    return GLCheck::VerifyCleanGLState("F18_T1_01", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F18_T1_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F18_T1_02");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;
    scene.camera.SetViewportSize(128u, 128u);

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    const std::array<RenderMode, 6> seq = {
        RenderMode::PathTraced,
        RenderMode::RasterPBR,
        RenderMode::AlbedoBuffer,
        RenderMode::NormalBuffer,
        RenderMode::BVHHeatmap,
        RenderMode::PathTraced,
    };
    for (const RenderMode m : seq) {
        vr->Render(scene, m, {});
        if (!GLCheck::VerifyCleanGLState("F18_T1_02_step", { 0u, 0u, true, true })) return 1;
    }
    return 0;
}

int Run_F18_T1_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F18_T1_03");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;
    scene.camera.SetViewportSize(128u, 128u);

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    for (int i = 0; i < 4; ++i) {
        vr->Render(scene, RenderMode::PathTraced, {});
    }
    if (vr->GetPathTracerStats().accumulatedSamples != 4u) {
        std::cerr << "Expected 4 samples before resize, got " << vr->GetPathTracerStats().accumulatedSamples << "\n";
        return 1;
    }

    vr->Resize(192u, 108u);
    scene.camera.SetViewportSize(192u, 108u);
    vr->Render(scene, RenderMode::PathTraced, {});

    GLint w = 0, h = 0;
    glGetTextureLevelParameteriv(vr->GetDisplayTextureID(), 0, GL_TEXTURE_WIDTH, &w);
    glGetTextureLevelParameteriv(vr->GetDisplayTextureID(), 0, GL_TEXTURE_HEIGHT, &h);
    if (w != 192 || h != 108) {
        std::cerr << "Display texture size mismatch after Resize: " << w << "x" << h << "\n";
        return 1;
    }
    if (vr->GetPathTracerStats().accumulatedSamples != 1u) {
        std::cerr << "Expected accumulatedSamples == 1 after resize+render, got "
                  << vr->GetPathTracerStats().accumulatedSamples << "\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F18_T1_03", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F18_T1_04(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F18_T1_04");
    if (!win) return 1;

    Scene cornell;
    if (!BuiltinScenes::LoadCornellBox(cornell)) return 1;
    cornell.camera.SetViewportSize(128u, 128u);

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    PathTracerSettings settings;
    settings.samplesPerFrame = 2u;
    for (int i = 0; i < 3; ++i) {
        vr->Render(cornell, RenderMode::PathTraced, settings);
    }
    const auto statsC = vr->GetPathTracerStats();
    if (statsC.accumulatedSamples != 6u || statsC.totalTriangles < 36u || statsC.bvhDepth == 0u) {
        std::cerr << "Cornell stats mismatch: samples=" << statsC.accumulatedSamples
                  << " tris=" << statsC.totalTriangles << " depth=" << statsC.bvhDepth << "\n";
        return 1;
    }

    Scene showcase;
    if (!BuiltinScenes::LoadPBRShowcase(showcase, args.assetsDir)) return 1;
    showcase.camera.SetViewportSize(128u, 128u);
    vr->Render(showcase, RenderMode::PathTraced, settings);
    const auto statsS = vr->GetPathTracerStats();
    if (statsS.totalTriangles <= 10000u || statsS.accumulatedSamples != 2u) {
        std::cerr << "Showcase stats mismatch: samples=" << statsS.accumulatedSamples
                  << " tris=" << statsS.totalTriangles << "\n";
        return 1;
    }
    return GLCheck::VerifyCleanGLState("F18_T1_04", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F18_T2_01(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F18_T2_01");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;
    scene.camera.SetViewportSize(96u, 96u);

    auto vr = ViewportRenderer::Create(96u, 96u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    vr->Render(scene, static_cast<RenderMode>(999), {});
    return GLCheck::VerifyCleanGLState("F18_T2_01", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F18_T2_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F18_T2_02");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    vr->Resize(0u, 0u);
    vr->Render(scene, RenderMode::PathTraced, {});
    vr->Resize(0u, 128u);
    vr->Render(scene, RenderMode::RasterPBR, {});
    vr->Resize(128u, 0u);
    vr->Render(scene, RenderMode::PathTraced, {});

    vr->Resize(128u, 128u);
    scene.camera.SetViewportSize(128u, 128u);
    vr->Render(scene, RenderMode::PathTraced, {});

    if (vr->GetDisplayTextureID() == 0u) return 1;
    if (!ExportTexturePPM(args.outDir / "f18_t2_02.ppm", vr->GetDisplayTextureID(), 128, 128)) return 1;
    return GLCheck::VerifyCleanGLState("F18_T2_02", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F18_T2_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F18_T2_03");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;

    auto vr = ViewportRenderer::Create(96u, 96u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    const std::array<RenderMode, 5> modes = {
        RenderMode::PathTraced, RenderMode::RasterPBR, RenderMode::AlbedoBuffer,
        RenderMode::NormalBuffer, RenderMode::BVHHeatmap
    };
    const std::array<std::pair<uint32_t, uint32_t>, 3> dims = {{
        { 96u, 96u }, { 160u, 120u }, { 128u, 128u }
    }};

    for (int i = 0; i < 25; ++i) {
        const auto [w, h] = dims[static_cast<size_t>(i % 3)];
        vr->Resize(w, h);
        scene.camera.SetViewportSize(w, h);
        vr->Render(scene, modes[static_cast<size_t>(i % 5)], {});
        if (!GLCheck::VerifyCleanGLState("F18_T2_03_step", { 0u, 0u, true, true })) return 1;
    }

    vr->Resize(128u, 128u);
    scene.camera.SetViewportSize(128u, 128u);
    vr->Render(scene, RenderMode::RasterPBR, {});
    if (!ExportTexturePPM(args.outDir / "f18_t2_03.ppm", vr->GetDisplayTextureID(), 128, 128)) return 1;
    return 0;
}

int Run_F18_T2_04(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F18_T2_04");
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;
    scene.camera.SetViewportSize(128u, 128u);

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    PathTracerSettings ptSettings;
    ptSettings.samplesPerFrame = 2u;
    for (int i = 0; i < 4; ++i) {
        vr->Render(scene, RenderMode::PathTraced, ptSettings);
    }
    if (!ExportTexturePPM(args.outDir / "f18_t2_04_before.ppm", vr->GetDisplayTextureID(), 128, 128)) return 1;

    for (int i = 0; i < 3; ++i) {
        vr->Render(scene, RenderMode::RasterPBR, ptSettings);
    }
    for (int i = 0; i < 4; ++i) {
        vr->Render(scene, RenderMode::PathTraced, ptSettings);
    }
    if (!ExportTexturePPM(args.outDir / "f18_t2_04_after.ppm", vr->GetDisplayTextureID(), 128, 128)) return 1;

    return GLCheck::VerifyCleanGLState("F18_T2_04", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F18_T2_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F18_T2_05");
    if (!win) return 1;

    Scene emptyScene;
    emptyScene.camera.SetViewportSize(96u, 96u);

    auto vr = ViewportRenderer::Create(96u, 96u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    const std::array<std::pair<RenderMode, const char*>, 5> modes = {{
        { RenderMode::PathTraced, "f18_t2_05_pathtraced.ppm" },
        { RenderMode::RasterPBR, "f18_t2_05_rasterpbr.ppm" },
        { RenderMode::AlbedoBuffer, "f18_t2_05_albedo.ppm" },
        { RenderMode::NormalBuffer, "f18_t2_05_normal.ppm" },
        { RenderMode::BVHHeatmap, "f18_t2_05_heatmap.ppm" },
    }};

    for (const auto& [mode, filename] : modes) {
        vr->Render(emptyScene, mode, {});
        if (!GLCheck::VerifyCleanGLState("F18_T2_05_mode", { 0u, 0u, true, true })) return 1;
        if (!ExportTexturePPM(args.outDir / filename, vr->GetDisplayTextureID(), 96, 96)) return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const CliArgs args = ParseArgs(argc, argv);
    if (args.caseId == "F16_T1_01") return Run_F16_T1_01(args);
    if (args.caseId == "F16_T1_02") return Run_F16_T1_02(args);
    if (args.caseId == "F16_T1_03") return Run_F16_T1_03(args);
    if (args.caseId == "F16_T1_04") return Run_F16_T1_04(args);
    if (args.caseId == "F16_T1_05") return Run_F16_T1_05(args);
    if (args.caseId == "F16_T2_01") return Run_F16_T2_01(args);
    if (args.caseId == "F16_T2_02") return Run_F16_T2_02(args);
    if (args.caseId == "F16_T2_03") return Run_F16_T2_03(args);
    if (args.caseId == "F16_T2_04") return Run_F16_T2_04(args);
    if (args.caseId == "F16_T2_05") return Run_F16_T2_05(args);

    if (args.caseId == "F17_T1_01") return Run_F17_T1_01(args);
    if (args.caseId == "F17_T1_02") return Run_F17_T1_02(args);
    if (args.caseId == "F17_T1_03") return Run_F17_T1_03(args);
    if (args.caseId == "F17_T1_04") return Run_F17_T1_04(args);
    if (args.caseId == "F17_T1_05") return Run_F17_T1_05(args);
    if (args.caseId == "F17_T2_01") return Run_F17_T2_01(args);
    if (args.caseId == "F17_T2_02") return Run_F17_T2_02(args);
    if (args.caseId == "F17_T2_03") return Run_F17_T2_03(args);
    if (args.caseId == "F17_T2_04") return Run_F17_T2_04(args);
    if (args.caseId == "F17_T2_05") return Run_F17_T2_05(args);

    if (args.caseId == "F18_T1_01") return Run_F18_T1_01(args);
    if (args.caseId == "F18_T1_02") return Run_F18_T1_02(args);
    if (args.caseId == "F18_T1_03") return Run_F18_T1_03(args);
    if (args.caseId == "F18_T1_04") return Run_F18_T1_04(args);
    if (args.caseId == "F18_T2_01") return Run_F18_T2_01(args);
    if (args.caseId == "F18_T2_02") return Run_F18_T2_02(args);
    if (args.caseId == "F18_T2_03") return Run_F18_T2_03(args);
    if (args.caseId == "F18_T2_04") return Run_F18_T2_04(args);
    if (args.caseId == "F18_T2_05") return Run_F18_T2_05(args);

    std::cerr << "Unknown --case argument: '" << args.caseId << "'\n";
    return 2;
}
