// Viewport & Editor E2E C++ Interface Contract Tests — Feature F19 (Dear ImGui Docking Editor & Telemetry)
// Built iff TARGET RealityTransformerEditor (M5) and M1-M4 libs exist.

#include "e2e_gl_helpers.hpp"

#include "core/Window.h"
#include "editor/ControlsPanel.h"
#include "editor/ImGuiLayer.h"
#include "editor/MaterialEditorPanel.h"
#include "editor/TelemetryPanel.h"
#include "editor/ViewportPanel.h"
#include "pathtracer/PathTracer.h"
#include "renderer/ViewportRenderer.h"
#include "rhi/GLCheck.h"
#include "scene/BuiltinScenes.h"
#include "scene/Scene.h"

#include <imgui.h>

#include <algorithm>
#include <array>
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
        args.outDir = fs::temp_directory_path() / "rt_e2e_ve_editor";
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

std::optional<Window> CreateHiddenGL46Window(uint32_t w = 1280u, uint32_t h = 720u) {
    WindowSpec spec;
    spec.width = w;
    spec.height = h;
    spec.title = "E2E_F19_Editor";
    spec.visible = false;
    spec.vsync = false;
    spec.debugContext = true;
    return Window::Create(spec);
}

bool ExportTexturePPM(const fs::path& path, uint32_t texId, int width, int height) {
    if (texId == 0 || width <= 0 || height <= 0) {
        return false;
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
    return E2E::WritePPM_RGBA8(path.string(), width, height, topDown);
}

int Run_F19_T1_01() {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;

    ImGuiLayer imgui;
    if (!imgui.Init(win->GetNativeWindow())) {
        std::cerr << "ImGuiLayer::Init failed\n";
        return 1;
    }
    if ((ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_DockingEnable) == 0) {
        std::cerr << "ImGuiConfigFlags_DockingEnable not enabled\n";
        imgui.Shutdown();
        return 1;
    }

    ViewportPanel viewportPanel;
    ControlsPanel controlsPanel;
    MaterialEditorPanel materialPanel;
    TelemetryPanel telemetryPanel;
    Scene scene;
    PathTracerSettings settings;
    RenderMode mode = RenderMode::PathTraced;

    for (int frame = 0; frame < 3; ++frame) {
        imgui.BeginFrame();
        imgui.BeginDockSpace();
        viewportPanel.OnImGuiRender(0u);
        controlsPanel.OnImGuiRender(mode, settings);
        materialPanel.OnImGuiRender(scene);
        telemetryPanel.OnImGuiRender({});
        imgui.EndDockSpace();
        imgui.EndFrame();
    }

    imgui.Shutdown();
    return GLCheck::VerifyCleanGLState("F19_T1_01", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F19_T1_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window(1280u, 720u);
    if (!win) return 1;

    ImGuiLayer imgui;
    if (!imgui.Init(win->GetNativeWindow())) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;

    auto vr = ViewportRenderer::Create(640u, 360u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    ViewportPanel viewportPanel;
    PathTracerSettings settings;

    for (int i = 0; i < 3; ++i) {
        imgui.BeginFrame();
        ImGui::SetNextWindowSize(ImVec2(640.0f, 360.0f), ImGuiCond_Always);
        viewportPanel.OnImGuiRender(vr->GetDisplayTextureID());
        const uint32_t pw = viewportPanel.GetWidth();
        const uint32_t ph = viewportPanel.GetHeight();
        if (pw > 0u && ph > 0u) {
            vr->Resize(pw, ph);
            scene.camera.SetViewportSize(pw, ph);
        }
        vr->Render(scene, RenderMode::PathTraced, settings);
        imgui.EndFrame();
    }
    const uint32_t preResizeSamples = vr->GetPathTracerStats().accumulatedSamples;
    if (preResizeSamples < 2u) {
        imgui.Shutdown();
        return 1;
    }

    // Resize panel to 960x540
    for (int i = 0; i < 2; ++i) {
        imgui.BeginFrame();
        ImGui::SetNextWindowSize(ImVec2(960.0f, 540.0f), ImGuiCond_Always);
        viewportPanel.OnImGuiRender(vr->GetDisplayTextureID());
        const uint32_t pw = viewportPanel.GetWidth();
        const uint32_t ph = viewportPanel.GetHeight();
        if (pw > 0u && ph > 0u) {
            vr->Resize(pw, ph);
            scene.camera.SetViewportSize(pw, ph);
        }
        vr->Render(scene, RenderMode::PathTraced, settings);
        imgui.EndFrame();
    }

    GLint texW = 0;
    GLint texH = 0;
    glGetTextureLevelParameteriv(vr->GetDisplayTextureID(), 0, GL_TEXTURE_WIDTH, &texW);
    glGetTextureLevelParameteriv(vr->GetDisplayTextureID(), 0, GL_TEXTURE_HEIGHT, &texH);
    if (texW <= 640 || texH <= 360) {
        std::cerr << "Viewport texture did not resize upward: " << texW << "x" << texH << "\n";
        imgui.Shutdown();
        return 1;
    }
    if (vr->GetPathTracerStats().accumulatedSamples > 2u) {
        std::cerr << "Expected accumulation reset on panel resize\n";
        imgui.Shutdown();
        return 1;
    }

    if (!ExportTexturePPM(args.outDir / "f19_t1_02.ppm", vr->GetDisplayTextureID(), texW, texH)) {
        imgui.Shutdown();
        return 1;
    }

    imgui.Shutdown();
    return GLCheck::VerifyCleanGLState("F19_T1_02", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F19_T1_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;

    ImGuiLayer imgui;
    if (!imgui.Init(win->GetNativeWindow())) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) {
        imgui.Shutdown();
        return 1;
    }
    scene.camera.SetViewportSize(128u, 128u);

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) {
        imgui.Shutdown();
        return 1;
    }

    ControlsPanel controls;
    RenderMode mode = RenderMode::PathTraced;
    PathTracerSettings settings;

    auto renderControlsFrame = [&]() {
        imgui.BeginFrame();
        controls.OnImGuiRender(mode, settings);
        imgui.EndFrame();
    };

    vr->Render(scene, mode, settings);
    vr->Render(scene, mode, settings);
    renderControlsFrame();
    if (vr->GetPathTracerStats().accumulatedSamples != 2u) {
        imgui.Shutdown();
        return 1;
    }

    // Toggling denoiser should preserve accumulated sample count
    settings.enableDenoiser = !settings.enableDenoiser;
    vr->Render(scene, mode, settings);
    renderControlsFrame();
    if (vr->GetPathTracerStats().accumulatedSamples != 3u) {
        imgui.Shutdown();
        return 1;
    }

    // Changing bounces / SPF / RR / NEE must reset accumulation
    settings.maxBounces = 16u;
    vr->Render(scene, mode, settings);
    if (vr->GetPathTracerStats().accumulatedSamples != 1u) {
        imgui.Shutdown();
        return 1;
    }

    settings.samplesPerFrame = 8u;
    vr->Render(scene, mode, settings);
    if (vr->GetPathTracerStats().accumulatedSamples != 8u) {
        imgui.Shutdown();
        return 1;
    }

    settings.enableRR = false;
    vr->Render(scene, mode, settings);
    if (vr->GetPathTracerStats().accumulatedSamples != 8u) {
        imgui.Shutdown();
        return 1;
    }

    settings.enableNEE = false;
    vr->Render(scene, mode, settings);
    if (vr->GetPathTracerStats().accumulatedSamples != 8u) {
        imgui.Shutdown();
        return 1;
    }

    // Cycle all 5 modes via ControlsPanel state
    const std::array<RenderMode, 5> modes = {
        RenderMode::PathTraced, RenderMode::RasterPBR, RenderMode::AlbedoBuffer,
        RenderMode::NormalBuffer, RenderMode::BVHHeatmap
    };
    for (RenderMode m : modes) {
        mode = m;
        renderControlsFrame();
        vr->Render(scene, mode, settings);
    }

    imgui.Shutdown();
    return GLCheck::VerifyCleanGLState("F19_T1_03", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F19_T1_04(const CliArgs& args) {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;

    ImGuiLayer imgui;
    if (!imgui.Init(win->GetNativeWindow())) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) {
        imgui.Shutdown();
        return 1;
    }
    scene.camera.SetViewportSize(128u, 128u);

    auto pt = PathTracer::Create(128u, 128u, args.shadersDir);
    if (!pt || !pt->IsValid()) {
        imgui.Shutdown();
        return 1;
    }

    MaterialEditorPanel matEditor;
    matEditor.SetSelectedMaterialIndex(0);

    pt->SyncScene(scene);
    for (int i = 0; i < 5; ++i) {
        pt->Render(scene.camera, {});
        imgui.BeginFrame();
        matEditor.OnImGuiRender(scene);
        imgui.EndFrame();
    }
    if (pt->GetAccumulatedSamples() != 5u) {
        imgui.Shutdown();
        return 1;
    }
    const uint32_t rebuildsBefore = pt->GetBVHRebuildCount();

    if (scene.materials.empty()) {
        imgui.Shutdown();
        return 1;
    }
    auto& mat = scene.materials[0];
    mat.albedo = { 0.2f, 0.8f, 0.4f };
    mat.roughness = 0.25f;
    mat.metallic = 0.5f;
    mat.ior = 1.6f;
    mat.transmission = 0.3f;
    mat.emissionStrength = 1.5f;
    scene.MarkMaterialsDirty();

    imgui.BeginFrame();
    matEditor.OnImGuiRender(scene);
    imgui.EndFrame();

    pt->SyncScene(scene);
    if (pt->GetAccumulatedSamples() != 0u) {
        std::cerr << "Expected accumulatedSamples == 0 immediately after material edit sync\n";
        imgui.Shutdown();
        return 1;
    }
    if (pt->GetBVHRebuildCount() != rebuildsBefore) {
        std::cerr << "Material-only edit unexpectedly triggered BVH rebuild\n";
        imgui.Shutdown();
        return 1;
    }

    pt->Render(scene.camera, {});
    if (pt->GetAccumulatedSamples() != 1u) {
        imgui.Shutdown();
        return 1;
    }

    imgui.Shutdown();
    return GLCheck::VerifyCleanGLState("F19_T1_04", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F19_T1_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;

    ImGuiLayer imgui;
    if (!imgui.Init(win->GetNativeWindow())) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;
    scene.camera.SetViewportSize(128u, 128u);

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    for (int i = 0; i < 5; ++i) {
        vr->Render(scene, RenderMode::PathTraced, {});
    }

    const auto statsCornell = vr->GetPathTracerStats();
    if (statsCornell.accumulatedSamples != 5u || statsCornell.totalTriangles == 0u || statsCornell.bvhDepth == 0u) {
        imgui.Shutdown();
        return 1;
    }

    TelemetryPanel telemetry;
    imgui.BeginFrame();
    telemetry.OnImGuiRender(statsCornell, 16.6f, 60.0f);
    imgui.EndFrame();

    // Switch scene to PBR Showcase
    Scene showcase;
    if (!BuiltinScenes::LoadPBRShowcase(showcase, args.assetsDir)) {
        imgui.Shutdown();
        return 1;
    }
    showcase.camera.SetViewportSize(128u, 128u);
    for (int i = 0; i < 2; ++i) {
        vr->Render(showcase, RenderMode::PathTraced, {});
    }
    const auto statsShowcase = vr->GetPathTracerStats();
    if (statsShowcase.totalTriangles <= 10000u || statsShowcase.accumulatedSamples != 2u) {
        imgui.Shutdown();
        return 1;
    }

    imgui.Shutdown();
    return GLCheck::VerifyCleanGLState("F19_T1_05", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F19_T2_01(const CliArgs& args) {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;
    scene.camera.SetViewportSize(128u, 128u);
    if (!scene.materials.empty()) {
        scene.materials[0].roughness = -1.0f;
        scene.materials[0].ior = -2.0f;
        scene.materials[0].emissionStrength = -10.0f;
        scene.MarkMaterialsDirty();
    }

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    PathTracerSettings badLow;
    badLow.maxBounces = 0u;
    badLow.samplesPerFrame = 0u;
    vr->Render(scene, RenderMode::PathTraced, badLow);

    PathTracerSettings badHigh;
    badHigh.maxBounces = 999u;
    badHigh.samplesPerFrame = 64u;
    vr->Render(scene, RenderMode::PathTraced, badHigh);

    return GLCheck::VerifyCleanGLState("F19_T2_01", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F19_T2_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;

    ImGuiLayer imgui;
    if (!imgui.Init(win->GetNativeWindow())) return 1;

    Scene scene;
    if (!BuiltinScenes::LoadCornellBox(scene)) return 1;

    auto vr = ViewportRenderer::Create(320u, 240u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    ViewportPanel viewportPanel;
    for (int i = 0; i < 3; ++i) {
        imgui.BeginFrame();
        ImGui::SetNextWindowCollapsed(true, ImGuiCond_Always);
        viewportPanel.OnImGuiRender(vr->GetDisplayTextureID());
        if (viewportPanel.GetWidth() > 0u && viewportPanel.GetHeight() > 0u) {
            vr->Resize(viewportPanel.GetWidth(), viewportPanel.GetHeight());
            scene.camera.SetViewportSize(viewportPanel.GetWidth(), viewportPanel.GetHeight());
        }
        vr->Render(scene, RenderMode::PathTraced, {});
        imgui.EndFrame();
    }

    // Expand back to 320x240
    imgui.BeginFrame();
    ImGui::SetNextWindowCollapsed(false, ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(320.0f, 240.0f), ImGuiCond_Always);
    viewportPanel.OnImGuiRender(vr->GetDisplayTextureID());
    vr->Resize(320u, 240u);
    scene.camera.SetViewportSize(320u, 240u);
    vr->Render(scene, RenderMode::PathTraced, {});
    imgui.EndFrame();

    if (!ExportTexturePPM(args.outDir / "f19_t2_02.ppm", vr->GetDisplayTextureID(), 320, 240)) {
        imgui.Shutdown();
        return 1;
    }

    imgui.Shutdown();
    return GLCheck::VerifyCleanGLState("F19_T2_02", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F19_T2_03() {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;

    ImGuiLayer imgui;
    if (!imgui.Init(win->GetNativeWindow())) return 1;

    Scene emptyScene;
    MaterialEditorPanel materialPanel;
    materialPanel.SetSelectedMaterialIndex(-1);

    for (int i = 0; i < 3; ++i) {
        imgui.BeginFrame();
        if (i == 1) {
            materialPanel.SetSelectedMaterialIndex(999);
        }
        materialPanel.OnImGuiRender(emptyScene);
        imgui.EndFrame();
    }

    imgui.Shutdown();
    return GLCheck::VerifyCleanGLState("F19_T2_03", { 0u, 0u, true, true }) ? 0 : 1;
}

int Run_F19_T2_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window();
    if (!win) return 1;

    auto vr = ViewportRenderer::Create(128u, 128u, args.shadersDir);
    if (!vr || !vr->IsValid()) return 1;

    for (int cycle = 0; cycle < 8; ++cycle) {
        Scene scene;
        const int which = cycle % 3;
        if (which == 0) {
            if (!BuiltinScenes::LoadCornellBox(scene)) return 1;
        } else if (which == 1) {
            if (!BuiltinScenes::LoadPBRShowcase(scene, args.assetsDir)) return 1;
        }
        scene.camera.SetViewportSize(128u, 128u);
        vr->Render(scene, RenderMode::PathTraced, {});
        vr->Render(scene, RenderMode::PathTraced, {});
        const auto stats = vr->GetPathTracerStats();
        if (stats.accumulatedSamples != 2u) return 1;
        if (which == 0 && stats.totalTriangles == 0u) return 1;
        if (which == 1 && stats.totalTriangles <= 10000u) return 1;
        if (which == 2 && stats.totalTriangles != 0u) return 1;
    }

    return GLCheck::VerifyCleanGLState("F19_T2_05", { 0u, 0u, true, true }) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const CliArgs args = ParseArgs(argc, argv);
    if (args.caseId == "F19_T1_01") return Run_F19_T1_01();
    if (args.caseId == "F19_T1_02") return Run_F19_T1_02(args);
    if (args.caseId == "F19_T1_03") return Run_F19_T1_03(args);
    if (args.caseId == "F19_T1_04") return Run_F19_T1_04(args);
    if (args.caseId == "F19_T1_05") return Run_F19_T1_05(args);
    if (args.caseId == "F19_T2_01") return Run_F19_T2_01(args);
    if (args.caseId == "F19_T2_02") return Run_F19_T2_02(args);
    if (args.caseId == "F19_T2_03") return Run_F19_T2_03();
    if (args.caseId == "F19_T2_05") return Run_F19_T2_05(args);

    std::cerr << "Unknown --case argument: '" << args.caseId << "'\n";
    return 2;
}
