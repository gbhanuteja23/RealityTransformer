#include "editor/ControlsPanel.h"

#include <imgui.h>

#include <algorithm>

namespace RealityTransformer {

bool ControlsPanel::OnImGuiRender(RenderMode& mode, PathTracerSettings& settings) {
    bool changed = false;
    if (!ImGui::Begin("Render Controls")) {
        ImGui::End();
        return false;
    }

    static constexpr const char* kModeNames[] = {
        "PathTraced",
        "RasterPBR",
        "AlbedoBuffer",
        "NormalBuffer",
        "BVHHeatmap"
    };

    const float neededLabel = ImGui::CalcTextSize("Samples / Frame").x + ImGui::GetStyle().ItemInnerSpacing.x + 8.0f;
    const float labelSpace = std::min(neededLabel, ImGui::GetContentRegionAvail().x * 0.45f);
    ImGui::PushItemWidth(-labelSpace);

    int modeIdx = static_cast<int>(mode);
    if (modeIdx < 0 || modeIdx >= 5) {
        modeIdx = 0;
    }
    if (ImGui::Combo("Render Mode", &modeIdx, kModeNames, 5)) {
        mode = static_cast<RenderMode>(modeIdx);
        changed = true;
    }

    ImGui::Separator();
    ImGui::TextUnformatted("Path Tracer");

    int bounces = static_cast<int>(std::clamp(settings.maxBounces, 1u, 32u));
    if (ImGui::SliderInt("Max Bounces", &bounces, 1, 32)) {
        settings.maxBounces = static_cast<uint32_t>(bounces);
        changed = true;
    }

    int spf = static_cast<int>(std::clamp(settings.samplesPerFrame, 1u, 16u));
    if (ImGui::SliderInt("Samples / Frame", &spf, 1, 16)) {
        settings.samplesPerFrame = static_cast<uint32_t>(spf);
        changed = true;
    }

    const float availW = ImGui::GetContentRegionAvail().x;
    const float checkboxRowNeed =
        ImGui::CalcTextSize("Russian Roulette").x +
        ImGui::CalcTextSize("Next Event Estimation (NEE)").x +
        ImGui::CalcTextSize("Oren-Nayar Diffuse").x +
        ImGui::GetFrameHeight() * 3.0f + ImGui::GetStyle().ItemSpacing.x * 6.0f;
    const bool inlineCheckboxes = (availW >= checkboxRowNeed);

    if (ImGui::Checkbox("Russian Roulette", &settings.enableRR)) {
        changed = true;
    }
    if (inlineCheckboxes) {
        ImGui::SameLine();
    }
    if (ImGui::Checkbox("Next Event Estimation (NEE)", &settings.enableNEE)) {
        changed = true;
    }
    if (inlineCheckboxes) {
        ImGui::SameLine();
    }
    if (ImGui::Checkbox("Oren-Nayar Diffuse", &settings.enableOrenNayar)) {
        changed = true;
    }

    ImGui::Separator();
    ImGui::TextUnformatted("A-Trous Denoiser");
    if (ImGui::Checkbox("Enable Denoiser", &settings.enableDenoiser)) {
        changed = true;
    }
    if (ImGui::SliderFloat("Phi Color", &settings.denoiser.phiColor, 0.05f, 4.0f)) {
        changed = true;
    }
    if (ImGui::SliderFloat("Phi Normal", &settings.denoiser.phiNormal, 0.05f, 2.0f)) {
        changed = true;
    }
    if (ImGui::SliderFloat("Phi Albedo", &settings.denoiser.phiAlbedo, 0.05f, 2.0f)) {
        changed = true;
    }

    ImGui::PopItemWidth();
    ImGui::End();
    return changed;
}

} // namespace RealityTransformer
