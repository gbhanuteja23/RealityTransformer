#pragma once

#include "renderer/ViewportRenderer.h"

namespace RealityTransformer {

class TelemetryPanel {
public:
    TelemetryPanel() = default;

    void OnImGuiRender(const PathTracerStats& stats, float frameMs = 0.0f, float fps = 0.0f);
};

} // namespace RealityTransformer
