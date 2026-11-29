#pragma once

#include "pathtracer/PathTracer.h"
#include "renderer/ViewportRenderer.h"

namespace RealityTransformer {

class ControlsPanel {
public:
    ControlsPanel() = default;

    bool OnImGuiRender(RenderMode& mode, PathTracerSettings& settings);
};

} // namespace RealityTransformer
