// Pairwise Tier 3 C++ Interface Contract Tests — M4 Renderer (P19, P20, P21, P22, P23)
// Built iff RealityTransformerRenderer, PathTracer, Scene, RHI, and Core exist.

#include "e2e_gl_helpers.hpp"

#include "core/Window.h"
#include "pathtracer/PathTracer.h"
#include "renderer/DisplayPass.h"
#include "renderer/RasterPreviewPass.h"
#include "renderer/ViewportRenderer.h"
#include "rhi/Framebuffer.h"
#include "rhi/GLCheck.h"
#include "scene/BuiltinScenes.h"
#include "scene/Scene.h"

#include <glad/gl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace RealityTransformer;

struct CliArgs {
    std::string caseId;
    fs::path outDir;
};

CliArgs ParseArgs(int argc, char** argv) {
    CliArgs args;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--case") {
            args.caseId = argv[++i];
        } else if (key == "--out-dir") {
            args.outDir = argv[++i];
        }
    }
    return args;
}

std::optional<Window> CreateHiddenGL46Window(const char* title) {
    WindowSpec spec{};
    spec.title = title;
    spec.width = 320;
    spec.height = 240;
    spec.visible = false;
    spec.debugContext = true;
    return Window::Create(spec);
}

std::vector<uint8_t> ReadTextureRGBA8(uint32_t texId, int width, int height) {
    std::vector<uint8_t> pixels(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u, 0u);
    if (texId == 0u || width <= 0 || height <= 0) {
        return pixels;
    }
    glGetTextureImage(
        texId,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        static_cast<GLsizei>(pixels.size()),
        pixels.data());
    return pixels;
}

bool WriteTexturePPMTopDown(const fs::path& path, uint32_t texId, int width, int height) {
    const std::vector<uint8_t> bottomUp = ReadTextureRGBA8(texId, width, height);
    if (bottomUp.size() < static_cast<size_t>(width) * static_cast<size_t>(height) * 4u) {
        return false;
    }
    std::vector<uint8_t> topDown(bottomUp.size());
    const size_t rowBytes = static_cast<size_t>(width) * 4u;
    for (int y = 0; y < height; ++y) {
        const size_t srcRow = static_cast<size_t>(height - 1 - y) * rowBytes;
        const size_t dstRow = static_cast<size_t>(y) * rowBytes;
        std::copy_n(bottomUp.data() + srcRow, rowBytes, topDown.data() + dstRow);
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path(), ec);
    }
    return E2E::WritePPM_RGBA8(path.string(), width, height, topDown);
}

// P19 (F5 + F15 + F17): HDR -> ATrous -> ACES/sRGB DisplayPass outputs valid [0,255] LDR with zero GL errors
int Run_P19(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_PW_P19");
    if (!win || !win->IsValid()) {
        return 1;
    }
    constexpr uint32_t W = 128;
    constexpr uint32_t H = 128;

    Scene cornell;
    if (!BuiltinScenes::LoadCornellBox(cornell)) {
        return 1;
    }
    cornell.camera.SetViewportSize(W, H);

    auto vr = ViewportRenderer::Create(W, H, PathTracer::ResolveDefaultShadersDir());
    if (!vr) {
        return 1;
    }

    PathTracerSettings settings;
    settings.enableDenoiser = true;
    settings.samplesPerFrame = 1u;
    vr->Render(cornell, RenderMode::PathTraced, settings);

    const uint32_t dispTex = vr->GetDisplayTextureID();
    if (dispTex == 0u) {
        return 1;
    }
    if (!args.outDir.empty()) {
        if (!WriteTexturePPMTopDown(args.outDir / "p19_display.ppm", dispTex, static_cast<int>(W), static_cast<int>(H))) {
            return 1;
        }
    }
    return GLCheck::VerifyCleanGLState("P19", {0u, 0u, true, true}) ? 0 : 1;
}

// P20 (F15 + F16): Toggling denoiser off during mode switches leaves zero stale FBO/texture state
int Run_P20() {
    auto win = CreateHiddenGL46Window("E2E_PW_P20");
    if (!win || !win->IsValid()) {
        return 1;
    }
    constexpr uint32_t W = 128;
    constexpr uint32_t H = 128;

    Scene cornell;
    if (!BuiltinScenes::LoadCornellBox(cornell)) {
        return 1;
    }
    cornell.camera.SetViewportSize(W, H);

    auto vr = ViewportRenderer::Create(W, H, PathTracer::ResolveDefaultShadersDir());
    if (!vr) {
        return 1;
    }

    PathTracerSettings settings;
    settings.enableDenoiser = true;
    vr->Render(cornell, RenderMode::PathTraced, settings);
    const std::vector<uint8_t> denOn = ReadTextureRGBA8(vr->GetDisplayTextureID(), static_cast<int>(W), static_cast<int>(H));
    if (!GLCheck::VerifyCleanGLState("P20_1", {0u, 0u, true, true})) {
        return 1;
    }

    vr->Render(cornell, RenderMode::RasterPBR, settings);
    if (!GLCheck::VerifyCleanGLState("P20_2", {0u, 0u, true, true})) {
        return 1;
    }

    settings.enableDenoiser = false;
    vr->Render(cornell, RenderMode::PathTraced, settings);
    const std::vector<uint8_t> denOff = ReadTextureRGBA8(vr->GetDisplayTextureID(), static_cast<int>(W), static_cast<int>(H));
    if (!GLCheck::VerifyCleanGLState("P20_3", {0u, 0u, true, true})) {
        return 1;
    }

    vr->Render(cornell, RenderMode::RasterPBR, settings);
    if (!GLCheck::VerifyCleanGLState("P20_4", {0u, 0u, true, true})) {
        return 1;
    }

    if (denOn == denOff) {
        std::cerr << "P20: PathTraced denoiser=false appears to reuse stale denoised output\n";
        return 1;
    }
    return 0;
}

// P21 (F16 + F17): RasterPreviewPass + sky gradient + DisplayPass matches PathTraced camera framing
int Run_P21(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_PW_P21");
    if (!win || !win->IsValid()) {
        return 1;
    }
    constexpr uint32_t W = 128;
    constexpr uint32_t H = 128;

    Scene showcase;
    if (!BuiltinScenes::LoadPBRShowcase(showcase, BuiltinScenes::ResolveDefaultAssetsRoot())) {
        return 1;
    }
    showcase.camera.SetViewportSize(W, H);

    auto vr = ViewportRenderer::Create(W, H, PathTracer::ResolveDefaultShadersDir());
    if (!vr) {
        return 1;
    }

    PathTracerSettings ptSettings;
    ptSettings.samplesPerFrame = 4u;
    for (int f = 0; f < 4; ++f) {
        vr->Render(showcase, RenderMode::PathTraced, ptSettings);
    }
    if (!args.outDir.empty()) {
        WriteTexturePPMTopDown(args.outDir / "p21_pathtraced.ppm", vr->GetDisplayTextureID(), static_cast<int>(W), static_cast<int>(H));
    }

    vr->Render(showcase, RenderMode::RasterPBR, ptSettings);
    if (!args.outDir.empty()) {
        WriteTexturePPMTopDown(args.outDir / "p21_raster.ppm", vr->GetDisplayTextureID(), static_cast<int>(W), static_cast<int>(H));
    }

    return GLCheck::VerifyCleanGLState("P21", {0u, 0u, true, true}) ? 0 : 1;
}

// P22 (F10 + F17 + F18): All 5 RenderModes render distinct valid images on Cornell Box
int Run_P22(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_PW_P22");
    if (!win || !win->IsValid()) {
        return 1;
    }
    constexpr uint32_t W = 128;
    constexpr uint32_t H = 128;

    Scene cornell;
    if (!BuiltinScenes::LoadCornellBox(cornell)) {
        return 1;
    }
    cornell.camera.SetViewportSize(W, H);

    auto vr = ViewportRenderer::Create(W, H, PathTracer::ResolveDefaultShadersDir());
    if (!vr) {
        return 1;
    }

    PathTracerSettings settings;
    settings.samplesPerFrame = 2u;

    struct ModeSpec {
        RenderMode mode;
        const char* file;
    };
    const std::array<ModeSpec, 5> modes = {{
        {RenderMode::PathTraced,   "p22_pathtraced.ppm"},
        {RenderMode::RasterPBR,    "p22_raster.ppm"},
        {RenderMode::AlbedoBuffer, "p22_albedo.ppm"},
        {RenderMode::NormalBuffer, "p22_normal.ppm"},
        {RenderMode::BVHHeatmap,   "p22_heatmap.ppm"},
    }};

    for (const auto& m : modes) {
        vr->Render(cornell, m.mode, settings);
        if (!args.outDir.empty()) {
            if (!WriteTexturePPMTopDown(args.outDir / m.file, vr->GetDisplayTextureID(), static_cast<int>(W), static_cast<int>(H))) {
                return 1;
            }
        }
        if (!GLCheck::VerifyCleanGLState("P22_mode", {0u, 0u, true, true})) {
            return 1;
        }
    }
    return 0;
}

// P23 (F16 + F18): Rapidly toggling RasterPBR <-> PathTraced over 20 frames passes VerifyCleanGLState()
int Run_P23() {
    auto win = CreateHiddenGL46Window("E2E_PW_P23");
    if (!win || !win->IsValid()) {
        return 1;
    }
    constexpr uint32_t W = 128;
    constexpr uint32_t H = 128;

    Scene cornell;
    if (!BuiltinScenes::LoadCornellBox(cornell)) {
        return 1;
    }
    cornell.camera.SetViewportSize(W, H);

    auto vr = ViewportRenderer::Create(W, H, PathTracer::ResolveDefaultShadersDir());
    if (!vr) {
        return 1;
    }

    PathTracerSettings settings;
    for (int f = 0; f < 20; ++f) {
        const RenderMode mode = (f % 2 == 0) ? RenderMode::RasterPBR : RenderMode::PathTraced;
        vr->Render(cornell, mode, settings);
        if (!GLCheck::VerifyCleanGLState("P23_frame", {0u, 0u, true, true})) {
            return 1;
        }
        if (vr->GetDisplayTextureID() == 0u) {
            return 1;
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const CliArgs args = ParseArgs(argc, argv);
    if (args.caseId == "P19") return Run_P19(args);
    if (args.caseId == "P20") return Run_P20();
    if (args.caseId == "P21") return Run_P21(args);
    if (args.caseId == "P22") return Run_P22(args);
    if (args.caseId == "P23") return Run_P23();

    std::cerr << "Unknown --case argument: '" << args.caseId << "'\n";
    return 2;
}
