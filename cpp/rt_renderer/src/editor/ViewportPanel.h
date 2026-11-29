#pragma once

#include <cstdint>

namespace RealityTransformer {

class ViewportPanel {
public:
    ViewportPanel() = default;

    void OnImGuiRender(uint32_t displayTexId);

    uint32_t GetWidth() const noexcept { return m_Width; }
    uint32_t GetHeight() const noexcept { return m_Height; }
    bool IsHovered() const noexcept { return m_Hovered; }
    bool IsFocused() const noexcept { return m_Focused; }

private:
    uint32_t m_Width = 0;
    uint32_t m_Height = 0;
    bool m_Hovered = false;
    bool m_Focused = false;
};

} // namespace RealityTransformer
