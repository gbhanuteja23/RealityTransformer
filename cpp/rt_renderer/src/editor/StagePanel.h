#pragma once

#include "scene/Scene.h"
#include "stage/StageManager.h"

#include <cstdint>
#include <functional>

namespace RealityTransformer {

class StagePanel {
public:
    StagePanel() = default;

    // Render dockable "Stage" panel showing OpenUSD prim hierarchy, eye toggles,
    // State Bridge status, and inline Transform / UsdPhysics / Material inspector.
    void OnImGuiRender(
        StageManager& stageManager,
        Scene& scene,
        PoseDriveOwner driveOwner,
        const std::function<void(int32_t)>& onJumpToMaterial = {});

    int32_t GetSelectedPrimIndex() const noexcept { return m_SelectedPrimIndex; }
    void ClearSelection() noexcept { m_SelectedPrimIndex = -1; }

private:
    void RenderPrimNodeRecursive(
        StageManager& stageManager,
        Scene& scene,
        uint32_t primIdx);

    int32_t m_SelectedPrimIndex = -1;
};

} // namespace RealityTransformer
