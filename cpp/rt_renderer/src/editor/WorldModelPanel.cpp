#include "editor/WorldModelPanel.h"

#include <imgui.h>

#include <algorithm>

namespace RealityTransformer {

bool WorldModelPanel::OnImGuiRender(WorldModelBridge& bridge, Scene& scene, bool& playing) {
    bool mutated = false;
    if (!ImGui::Begin("World Model Studio")) {
        ImGui::End();
        return false;
    }

    const auto mode = bridge.GetMode();
    const auto& tel = bridge.GetTelemetry();

    if (mode == WorldModelMode::None) {
        ImGui::TextDisabled("No World Model scene active.");
        ImGui::TextWrapped("Launch with --scene worldmodel_live or --scene worldmodel_replay.");
        ImGui::End();
        return false;
    }

    ImGui::Text("Mode: %s", mode == WorldModelMode::LiveSimulation ? "Live Jolt + ONNX Ghost" : "Offline Path-Traced Replay");
    ImGui::Text("Step: %llu (t = %.2f s)", static_cast<unsigned long long>(tel.stepIndex), tel.simTimeSec);
    ImGui::Separator();

    if (ImGui::Button(playing ? "Pause" : "Play")) {
        playing = !playing;
    }
    ImGui::SameLine();
    if (ImGui::Button("Step +1")) {
        playing = false;
        if (mode == WorldModelMode::LiveSimulation) {
            bridge.StepLive(scene);
        } else if (tel.replayFrameCount > 0) {
            bridge.SetReplayFrame(scene, (tel.replayFrameIndex + 1u) % tel.replayFrameCount);
        }
        mutated = true;
    }
    if (mode == WorldModelMode::LiveSimulation) {
        ImGui::SameLine();
        if (ImGui::Button("Reset")) {
            bridge.ResetEpisode(scene);
            mutated = true;
        }
    }

    bool showGhost = bridge.IsGhostVisible();
    if (ImGui::Checkbox("Show World-Model Ghost Overlay", &showGhost)) {
        bridge.SetGhostVisible(scene, showGhost);
        mutated = true;
    }

    const float neededLabel = ImGui::CalcTextSize("Ghost Re-Anchor Horizon").x + ImGui::GetStyle().ItemInnerSpacing.x + 8.0f;
    const float labelSpace = std::min(neededLabel, ImGui::GetContentRegionAvail().x * 0.58f);
    ImGui::PushItemWidth(-labelSpace);

    if (mode == WorldModelMode::LiveSimulation) {
        bool hiFi = tel.highFidelityRegime;
        if (ImGui::Checkbox("High-Fidelity Physics Regime (Stage 2)", &hiFi)) {
            bridge.SetRegime(scene, hiFi);
            mutated = true;
        }
        int reanchor = bridge.GetReanchorInterval();
        if (ImGui::SliderInt("Ghost Re-Anchor Horizon", &reanchor, 5, 60)) {
            bridge.SetReanchorInterval(reanchor);
        }
    } else if (tel.replayFrameCount > 1u) {
        int frame = static_cast<int>(tel.replayFrameIndex);
        if (ImGui::SliderInt("Replay Frame", &frame, 0, static_cast<int>(tel.replayFrameCount - 1u))) {
            playing = false;
            bridge.SetReplayFrame(scene, static_cast<uint32_t>(frame));
            mutated = true;
        }
    }

    ImGui::PopItemWidth();

    ImGui::Separator();
    ImGui::Text("Rover Drift:         %.4f m", tel.roverDriftM);
    ImGui::Text("Block Drift:         %.4f m", tel.blockDriftM);
    ImGui::Text("Epistemic Std:       %.5f", tel.epistemicStd);
    ImGui::Text("Reward (GT / Pred):  %.3f / %.3f", tel.gtReward, tel.predReward);
    if (tel.onnxLoaded) {
        ImGui::Text("C++ ONNX CPU Time:   %.3f ms", tel.onnxLatencyMs);
    }

    ImGui::End();
    return mutated;
}

} // namespace RealityTransformer
