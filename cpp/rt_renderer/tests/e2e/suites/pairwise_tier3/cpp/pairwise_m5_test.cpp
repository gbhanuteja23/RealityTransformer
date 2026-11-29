// Pairwise Tier 3 C++ Interface Contract Tests — M5 Editor (P24, P25)
// Built iff RealityTransformerEditor, Renderer, PathTracer, Scene, RHI, and Core exist.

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

#include <glad/gl.h>
#include <imgui.h>

#include <cstdint>
#include <iostream>
#include <optional>
#include <string>

namespace {

using namespace RealityTransformer;

std::string ParseCaseArg(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--case") {
            return argv[i + 1];
        }
    }
    return {};
}

std::optional<Window> CreateHiddenGL46Window(const char* title) {
    WindowSpec spec{};
    spec.title = title;
    spec.width = 1280;
    spec.height = 720;
    spec.visible = false;
    spec.debugContext = true;
    return Window::Create(spec);
}

// P24 (F18 + F19): ViewportRenderer resize + ViewportPanel resize resets accumulation and updates dimensions
int Run_P24() {
    auto win = CreateHiddenGL46Window("E2E_PW_P24");
    if (!win || !win->IsValid()) {
        return 1;
    }

    Scene cornell;
    if (!BuiltinScenes::LoadCornellBox(cornell)) {
        return 1;
    }

    auto vr = ViewportRenderer::Create(640u, 360u, PathTracer::ResolveDefaultShadersDir());
    if (!vr) {
        return 1;
    }

    ImGuiLayer imgui;
    if (!imgui.Init(win->GetNativeWindow())) {
        return 1;
    }

    ViewportPanel vpPanel;
    PathTracerSettings settings;
    settings.samplesPerFrame = 1u;

    for (int f = 0; f < 3; ++f) {
        imgui.BeginFrame();
        ImGui::SetNextWindowSize(ImVec2(640.0f, 360.0f), ImGuiCond_Always);
        vpPanel.OnImGuiRender(vr->GetDisplayTextureID());
        const uint32_t pw = vpPanel.GetWidth();
        const uint32_t ph = vpPanel.GetHeight();
        if (pw > 0u && ph > 0u) {
            vr->Resize(pw, ph);
            cornell.camera.SetViewportSize(pw, ph);
        }
        vr->Render(cornell, RenderMode::PathTraced, settings);
        imgui.EndFrame();
    }
    if (vr->GetPathTracerStats().accumulatedSamples < 2u) {
        imgui.Shutdown();
        return 1;
    }

    GLint preW = 0;
    GLint preH = 0;
    glGetTextureLevelParameteriv(vr->GetDisplayTextureID(), 0, GL_TEXTURE_WIDTH, &preW);
    glGetTextureLevelParameteriv(vr->GetDisplayTextureID(), 0, GL_TEXTURE_HEIGHT, &preH);

    imgui.BeginFrame();
    ImGui::SetNextWindowSize(ImVec2(960.0f, 540.0f), ImGuiCond_Always);
    vpPanel.OnImGuiRender(vr->GetDisplayTextureID());
    const uint32_t newW = (vpPanel.GetWidth() > 0u) ? vpPanel.GetWidth() : 960u;
    const uint32_t newH = (vpPanel.GetHeight() > 0u) ? vpPanel.GetHeight() : 540u;
    vr->Resize(newW, newH);
    cornell.camera.SetViewportSize(newW, newH);
    vr->Render(cornell, RenderMode::PathTraced, settings);
    imgui.EndFrame();

    GLint texW = 0;
    GLint texH = 0;
    glGetTextureLevelParameteriv(vr->GetDisplayTextureID(), 0, GL_TEXTURE_WIDTH, &texW);
    glGetTextureLevelParameteriv(vr->GetDisplayTextureID(), 0, GL_TEXTURE_HEIGHT, &texH);

    const bool ok = (texW == static_cast<GLint>(newW) &&
                     texH == static_cast<GLint>(newH) &&
                     texW > preW &&
                     texH > preH &&
                     vr->GetPathTracerStats().accumulatedSamples == 1u);
    imgui.Shutdown();
    return (ok && GLCheck::VerifyCleanGLState("P24", {0u, 0u, true, true})) ? 0 : 1;
}

// P25 (F14 + F19): Live MaterialEditor / ControlsPanel mutations reset AccumulationBuffer immediately
int Run_P25() {
    auto win = CreateHiddenGL46Window("E2E_PW_P25");
    if (!win || !win->IsValid()) {
        return 1;
    }

    Scene cornell;
    if (!BuiltinScenes::LoadCornellBox(cornell)) {
        return 1;
    }
    cornell.camera.SetViewportSize(256u, 256u);

    auto vr = ViewportRenderer::Create(256u, 256u, PathTracer::ResolveDefaultShadersDir());
    if (!vr) {
        return 1;
    }

    ImGuiLayer imgui;
    if (!imgui.Init(win->GetNativeWindow())) {
        return 1;
    }

    ControlsPanel controlsPanel;
    MaterialEditorPanel materialPanel;
    materialPanel.SetSelectedMaterialIndex(0);

    RenderMode mode = RenderMode::PathTraced;
    PathTracerSettings settings;
    settings.samplesPerFrame = 1u;

    for (int f = 0; f < 5; ++f) {
        imgui.BeginFrame();
        imgui.BeginDockSpace();
        controlsPanel.OnImGuiRender(mode, settings);
        materialPanel.OnImGuiRender(cornell);
        vr->Render(cornell, mode, settings);
        imgui.EndDockSpace();
        imgui.EndFrame();
    }
    const uint32_t rebuildsBefore = vr->GetPathTracerStats().bvhRebuilds;
    if (vr->GetPathTracerStats().accumulatedSamples != 5u) {
        imgui.Shutdown();
        return 1;
    }

    // Simulate live MaterialEditor mutation alongside ImGui panel frame
    cornell.materials[0].albedo = glm::vec3(0.2f, 0.8f, 0.3f);
    cornell.MarkMaterialsDirty();
    imgui.BeginFrame();
    imgui.BeginDockSpace();
    controlsPanel.OnImGuiRender(mode, settings);
    materialPanel.OnImGuiRender(cornell);
    vr->Render(cornell, mode, settings);
    imgui.EndDockSpace();
    imgui.EndFrame();
    if (vr->GetPathTracerStats().accumulatedSamples != 1u ||
        vr->GetPathTracerStats().bvhRebuilds != rebuildsBefore) {
        imgui.Shutdown();
        return 1;
    }

    for (int f = 0; f < 2; ++f) {
        imgui.BeginFrame();
        imgui.BeginDockSpace();
        controlsPanel.OnImGuiRender(mode, settings);
        materialPanel.OnImGuiRender(cornell);
        vr->Render(cornell, mode, settings);
        imgui.EndDockSpace();
        imgui.EndFrame();
    }
    if (vr->GetPathTracerStats().accumulatedSamples != 3u) {
        imgui.Shutdown();
        return 1;
    }

    // Simulate ControlsPanel maxBounces edit alongside ImGui panel frame
    settings.maxBounces = 4u;
    imgui.BeginFrame();
    imgui.BeginDockSpace();
    controlsPanel.OnImGuiRender(mode, settings);
    materialPanel.OnImGuiRender(cornell);
    vr->Render(cornell, mode, settings);
    imgui.EndDockSpace();
    imgui.EndFrame();
    if (vr->GetPathTracerStats().accumulatedSamples != 1u) {
        imgui.Shutdown();
        return 1;
    }

    imgui.Shutdown();
    return GLCheck::VerifyCleanGLState("P25", {0u, 0u, true, true}) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string caseId = ParseCaseArg(argc, argv);
    if (caseId == "P24") return Run_P24();
    if (caseId == "P25") return Run_P25();

    std::cerr << "Unknown --case argument: '" << caseId << "'\n";
    return 2;
}
