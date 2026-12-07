#include "editor/WorldModelPanel.h"

#include <imgui.h>

#include <algorithm>

namespace RealityTransformer {

namespace {

const char* FlightPhaseName(int phase) {
    switch (phase) {
        case 0: return "GROUND ROLL / TAKEOFF";
        case 1: return "CLIMB";
        case 2: return "LEVEL CRUISE";
        case 3: return "APPROACH & FLARE";
        case 4: return "ROLLOUT BRAKING";
        case 5: return "LANDED & STOPPED";
        default: return "FLIGHT";
    }
}

ImVec4 FlightPhaseColor(int phase) {
    switch (phase) {
        case 0: return ImVec4(0.32f, 0.76f, 1.00f, 1.0f);
        case 1: return ImVec4(0.30f, 0.90f, 0.62f, 1.0f);
        case 2: return ImVec4(0.24f, 0.96f, 0.44f, 1.0f);
        case 3: return ImVec4(1.00f, 0.72f, 0.18f, 1.0f);
        case 4: return ImVec4(1.00f, 0.46f, 0.22f, 1.0f);
        case 5: return ImVec4(0.45f, 0.96f, 0.92f, 1.0f);
        default: return ImVec4(0.85f, 0.85f, 0.85f, 1.0f);
    }
}

} // namespace

bool WorldModelPanel::OnImGuiRender(WorldModelBridge& bridge, Scene& scene, bool& playing) {
    bool mutated = false;
    if (!ImGui::Begin("World Model Studio")) {
        ImGui::End();
        return false;
    }

    const auto mode = bridge.GetMode();
    const auto kind = bridge.GetSceneKind();
    const auto& tel = bridge.GetTelemetry();

    if (mode == WorldModelMode::None) {
        ImGui::TextDisabled("No World Model scene active.");
        ImGui::TextWrapped("Launch with --scene worldmodel_live, hal_tejas_live, or worldmodel_replay.");
        ImGui::End();
        return false;
    }

    if (kind == WorldModelSceneKind::HalTejasFlight3D && mode == WorldModelMode::LiveSimulation) {
        ImGui::Text("Mode: HAL Tejas 6-DOF Flight");
        ImGui::Text("Step: %llu (t = %.2f s)", static_cast<unsigned long long>(tel.stepIndex), tel.simTimeSec);
        ImGui::TextColored(FlightPhaseColor(tel.flightPhase), "Phase: %s", FlightPhaseName(tel.flightPhase));
        ImGui::Separator();

        // Prominent COMMAND LANDING / GO-AROUND button (also bound to hotkey L)
        const bool landingActive = bridge.IsLandingCommanded();
        if (!landingActive) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.56f, 0.26f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.18f, 0.68f, 0.32f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.10f, 0.46f, 0.20f, 1.0f));
            if (ImGui::Button("COMMAND LANDING (L)", ImVec2(-1.0f, 0.0f))) {
                bridge.SetLandingCommand(true);
                mutated = true;
            }
            ImGui::PopStyleColor(3);
        } else {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.84f, 0.46f, 0.08f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.94f, 0.54f, 0.12f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.70f, 0.36f, 0.06f, 1.0f));
            if (ImGui::Button("LANDING ACTIVE - Go Around (L)", ImVec2(-1.0f, 0.0f))) {
                bridge.SetLandingCommand(false);
                mutated = true;
            }
            ImGui::PopStyleColor(3);
        }

        if (ImGui::Button(playing ? "Pause" : "Play")) {
            playing = !playing;
        }
        ImGui::SameLine();
        if (ImGui::Button("Step +1")) {
            playing = false;
            bridge.StepLive(scene);
            mutated = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset Takeoff")) {
            bridge.ResetEpisode(scene);
            mutated = true;
        }

        ImGui::Separator();

        // Camera & Pilot Control selectors
        int camMode = static_cast<int>(bridge.GetFlightCameraMode());
        const char* camItems[] = { "Chase Cam", "Runway Tower", "Wingtip Cam", "Free Fly (WASD)" };
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::Combo("##FlightCamera", &camMode, camItems, 4)) {
            bridge.SetFlightCameraMode(static_cast<FlightCameraMode>(camMode));
        }

        bool manualCtrl = bridge.IsManualControl();
        if (ImGui::Checkbox("Manual Flight Override (W/S/A/D/Q/E)", &manualCtrl)) {
            bridge.SetManualControl(manualCtrl);
        }
        if (!manualCtrl) {
            ImGui::TextDisabled("Pilot: %s", tel.pilotOnnxLoaded ? "Trained ONNX SAC Pilot" : "FBW Fallback Autopilot");
        }

        bool showGhost = bridge.IsGhostVisible();
        if (ImGui::Checkbox("Show World-Model Ghost Tejas", &showGhost)) {
            bridge.SetGhostVisible(scene, showGhost);
            mutated = true;
        }

        // Live Flight HUD Telemetry
        ImGui::Separator();
        const float airspeedKt = tel.airspeedMps * 1.943844f;
        ImGui::Text("Airspeed:      %.1f m/s (%.0f kt)", tel.airspeedMps, airspeedKt);
        ImGui::Text("Altitude AGL:  %.1f m", tel.altitudeAglM);
        ImGui::Text("Vertical Spd:  %+.1f m/s", tel.verticalSpeedMps);
        ImGui::Text("Angle of Atk:  %+.1f deg", tel.aoaDeg);
        ImGui::Text("Throttle:      %.0f%%  %s", tel.throttle01 * 100.0f, tel.onGround ? "[ON GROUND]" : "[AIRBORNE]");
        ImGui::Text("Ghost Drift:   %.3f m", tel.roverDriftM);
        ImGui::Text("Epistemic Std: %.5f", tel.epistemicStd);
        if (tel.onnxLoaded || tel.pilotOnnxLoaded) {
            ImGui::Text("ONNX CPU:      WM %.2f ms | Pilot %.2f ms", tel.onnxLatencyMs, tel.pilotLatencyMs);
        }

        // Live Atmospheric & Runway Physics Parameters
        ImGui::Separator();
        if (ImGui::CollapsingHeader("Flight Environment Physics", ImGuiTreeNodeFlags_DefaultOpen)) {
            FlightEnvParams p = bridge.GetFlightEnvParams();
            bool envChanged = false;
            const float lblW = std::min(ImGui::CalcTextSize("Ground Friction").x + 12.0f, ImGui::GetContentRegionAvail().x * 0.50f);
            ImGui::PushItemWidth(-lblW);
            envChanged |= ImGui::SliderFloat("Wind Speed", &p.windSpeedMps, 0.0f, 25.0f, "%.1f m/s");
            envChanged |= ImGui::SliderFloat("Wind Dir", &p.windDirDeg, 0.0f, 360.0f, "%.0f deg");
            envChanged |= ImGui::SliderFloat("Air Drag", &p.airDragScale, 0.2f, 3.0f, "%.2fx");
            envChanged |= ImGui::SliderFloat("Ground Friction", &p.groundFriction, 0.1f, 1.5f, "%.2f");
            envChanged |= ImGui::SliderFloat("Gravity", &p.gravityY, -20.0f, -2.0f, "%.2f m/s2");
            envChanged |= ImGui::Checkbox("Stage 2 Turbulence Gusts", &p.enableGusts);
            int reanchor = bridge.GetReanchorInterval();
            if (ImGui::SliderInt("Ghost Horizon", &reanchor, 5, 60)) {
                bridge.SetReanchorInterval(reanchor);
            }
            ImGui::PopItemWidth();
            if (envChanged) {
                bridge.SetFlightEnvParams(p);
                mutated = true;
            }
        }

        ImGui::End();
        return mutated;
    }

    // Standard RoverPusher3D Live / Offline Replay panel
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
