#pragma once

#include "scene/Scene.h"
#include "worldmodel/WorldModelBridge.h"

namespace RealityTransformer {

class WorldModelPanel {
public:
    WorldModelPanel() = default;

    // Returns true if user requested a manual step/frame change
    bool OnImGuiRender(WorldModelBridge& bridge, Scene& scene, bool& playing);
};

} // namespace RealityTransformer
