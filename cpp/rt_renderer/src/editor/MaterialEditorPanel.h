#pragma once

#include "scene/Scene.h"

namespace RealityTransformer {

class MaterialEditorPanel {
public:
    MaterialEditorPanel() = default;

    void SetSelectedMaterialIndex(int index) noexcept { m_SelectedIndex = index; }
    int GetSelectedMaterialIndex() const noexcept { return m_SelectedIndex; }

    bool OnImGuiRender(Scene& scene);

private:
    int m_SelectedIndex = 0;
};

} // namespace RealityTransformer
