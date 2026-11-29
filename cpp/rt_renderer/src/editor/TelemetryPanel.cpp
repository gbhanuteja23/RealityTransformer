#include "editor/TelemetryPanel.h"

#include <imgui.h>

namespace RealityTransformer {

void TelemetryPanel::OnImGuiRender(const PathTracerStats& stats, float frameMs, float fps) {
    if (!ImGui::Begin("Telemetry")) {
        ImGui::End();
        return;
    }

    ImGui::Text("FPS: %.1f (%.2f ms)", fps, frameMs);
    ImGui::Separator();
    ImGui::Text("Accumulated Samples: %u", stats.accumulatedSamples);
    ImGui::Text("Total Triangles:     %u", stats.totalTriangles);
    ImGui::Text("BVH Depth:           %u", stats.bvhDepth);
    ImGui::Text("BVH Rebuilds:        %u", stats.bvhRebuilds);

    ImGui::End();
}

} // namespace RealityTransformer
