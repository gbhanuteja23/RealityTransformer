#include "editor/MaterialEditorPanel.h"

#include <imgui.h>

#include <algorithm>
#include <string>

namespace RealityTransformer {

bool MaterialEditorPanel::OnImGuiRender(Scene& scene) {
    bool changed = false;
    if (!ImGui::Begin("Material Editor")) {
        ImGui::End();
        return false;
    }

    if (scene.materials.empty()) {
        ImGui::TextDisabled("No materials in scene.");
        ImGui::End();
        return false;
    }

    const int count = static_cast<int>(scene.materials.size());
    if (m_SelectedIndex < 0 || m_SelectedIndex >= count) {
        m_SelectedIndex = 0;
    }

    const float neededLabel = ImGui::CalcTextSize("Emission Strength").x + ImGui::GetStyle().ItemInnerSpacing.x + 8.0f;
    const float labelSpace = std::min(neededLabel, ImGui::GetContentRegionAvail().x * 0.52f);
    ImGui::PushItemWidth(-labelSpace);

    const char* currentLabel = scene.materials[static_cast<size_t>(m_SelectedIndex)].name.c_str();
    if (ImGui::BeginCombo("Material", currentLabel)) {
        for (int i = 0; i < count; ++i) {
            const bool selected = (i == m_SelectedIndex);
            const std::string itemLabel = scene.materials[static_cast<size_t>(i)].name + "##" + std::to_string(i);
            if (ImGui::Selectable(itemLabel.c_str(), selected)) {
                m_SelectedIndex = i;
            }
            if (selected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }

    Material& mat = scene.materials[static_cast<size_t>(m_SelectedIndex)];
    ImGui::Separator();

    if (ImGui::ColorEdit3("Albedo", &mat.albedo.x)) {
        changed = true;
    }
    if (ImGui::SliderFloat("Roughness", &mat.roughness, 0.0f, 1.0f)) {
        changed = true;
    }
    if (ImGui::SliderFloat("Metallic", &mat.metallic, 0.0f, 1.0f)) {
        changed = true;
    }
    if (ImGui::SliderFloat("IOR", &mat.ior, 1.0f, 2.5f)) {
        changed = true;
    }
    if (ImGui::SliderFloat("Transmission", &mat.transmission, 0.0f, 1.0f)) {
        changed = true;
    }
    if (ImGui::ColorEdit3("Emission Color", &mat.emissionColor.x)) {
        changed = true;
    }
    if (ImGui::SliderFloat("Emission Strength", &mat.emissionStrength, 0.0f, 30.0f)) {
        changed = true;
    }

    if (changed) {
        mat.roughness = std::clamp(mat.roughness, 0.0f, 1.0f);
        mat.metallic = std::clamp(mat.metallic, 0.0f, 1.0f);
        mat.ior = std::clamp(mat.ior, 1.0f, 3.0f);
        mat.transmission = std::clamp(mat.transmission, 0.0f, 1.0f);
        mat.emissionStrength = std::max(0.0f, mat.emissionStrength);
        scene.MarkMaterialsDirty();
    }

    ImGui::PopItemWidth();
    ImGui::End();
    return changed;
}

} // namespace RealityTransformer
