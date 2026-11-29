#include "editor/ViewportPanel.h"

#include <imgui.h>

#include <algorithm>
#include <cstdint>

namespace RealityTransformer {

void ViewportPanel::OnImGuiRender(uint32_t displayTexId) {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    const bool open = ImGui::Begin("Viewport");
    ImGui::PopStyleVar();

    if (!open) {
        m_Width = 0;
        m_Height = 0;
        m_Hovered = false;
        m_Focused = false;
        ImGui::End();
        return;
    }

    m_Hovered = ImGui::IsWindowHovered();
    m_Focused = ImGui::IsWindowFocused();

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    m_Width = (avail.x > 0.0f) ? static_cast<uint32_t>(avail.x) : 0u;
    m_Height = (avail.y > 0.0f) ? static_cast<uint32_t>(avail.y) : 0u;

    if (displayTexId != 0u && m_Width > 0u && m_Height > 0u) {
        const ImTextureID texHandle = static_cast<ImTextureID>(static_cast<uintptr_t>(displayTexId));
        ImGui::Image(texHandle, avail, ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));
    }

    ImGui::End();
}

} // namespace RealityTransformer
