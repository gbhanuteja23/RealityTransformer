#pragma once

#include "scene/Scene.h"

#include "rt_infer/world_model_runner.hpp"
#include "rt_sim/vec_env_runner.hpp"

#include <glm/vec3.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace RealityTransformer {

enum class WorldModelMode : uint32_t {
    None = 0,
    LiveSimulation = 1,
    OfflineReplay = 2
};

enum class WorldModelSceneKind : uint32_t {
    RoverPusher3D = 0,
    HalTejasFlight3D = 1
};

enum class FlightCameraMode : uint32_t {
    Chase = 0,
    RunwayTower = 1,
    Wingtip = 2,
    FreeFly = 3
};

struct FlightEnvParams {
    float windSpeedMps = 4.0f;
    float windDirDeg = 35.0f;       // 0 = tailwind (+Z), 180 = headwind (-Z), 90 = crosswind (+X)
    float airDragScale = 1.0f;
    float groundFriction = 0.60f;
    float gravityY = -9.81f;
    bool enableGusts = true;
};

struct WorldModelTelemetry {
    uint64_t stepIndex = 0;
    double simTimeSec = 0.0;
    float roverDriftM = 0.0f;
    float blockDriftM = 0.0f;
    float epistemicStd = 0.0f;
    float gtReward = 0.0f;
    float predReward = 0.0f;
    float onnxLatencyMs = 0.0f;
    float pilotLatencyMs = 0.0f;
    uint32_t replayFrameIndex = 0;
    uint32_t replayFrameCount = 0;
    bool onnxLoaded = false;
    bool pilotOnnxLoaded = false;
    bool highFidelityRegime = true;

    // HAL Tejas 6-DOF Flight telemetry
    float airspeedMps = 0.0f;
    float altitudeAglM = 0.0f;
    float aoaDeg = 0.0f;
    float verticalSpeedMps = 0.0f;
    float groundSpeedMps = 0.0f;
    float throttle01 = 0.0f;
    bool onGround = true;
    bool landingCommanded = false;
    int flightPhase = 0; // 0=GroundRoll, 1=Climb, 2=Cruise, 3=Approach/Flare, 4=RolloutBrake, 5=Landed
    glm::vec3 jetPosition{ 0.0f, 1.55f, 0.0f };
    glm::vec3 jetForward{ 0.0f, 0.0f, 1.0f };
};

class WorldModelBridge {
public:
    WorldModelBridge() = default;

    // Mode A1: Live headless Jolt RoverPusher3D + C++ ONNX Runtime Ghost World Model overlay
    bool InitLive(
        Scene& scene,
        const std::filesystem::path& onnxModelPath,
        bool highFidelity = true,
        uint64_t seed = 2026ULL);

    // Mode A2: Live headless Jolt HAL Tejas 6-DOF Flight + ONNX Neural Pilot + ONNX Ghost World Model
    bool InitHalTejasLive(
        Scene& scene,
        const std::filesystem::path& onnxWmPath,
        const std::filesystem::path& onnxPilotPath,
        bool highFidelity = true,
        uint64_t seed = 2026ULL);

    // Mode B: Offline replay from Python-exported ghost_trajectory_hifi.json
    bool InitReplay(
        Scene& scene,
        const std::filesystem::path& trajectoryJsonPath);

    void SetRegime(Scene& scene, bool highFidelity);
    void ResetEpisode(Scene& scene, uint64_t seed = 2026ULL);
    void StepLive(Scene& scene);
    void SetReplayFrame(Scene& scene, uint32_t frameIdx);

    void SetGhostVisible(Scene& scene, bool visible);
    bool IsGhostVisible() const noexcept { return m_ShowGhost; }
    void SetReanchorInterval(int steps) noexcept { m_ReanchorEvery = (steps < 1) ? 1 : steps; }
    int GetReanchorInterval() const noexcept { return m_ReanchorEvery; }

    // HAL Tejas interactive flight controls
    void SetLandingCommand(bool commandLanding);
    bool IsLandingCommanded() const noexcept { return m_LandingCommanded; }
    void SetFlightEnvParams(const FlightEnvParams& params);
    const FlightEnvParams& GetFlightEnvParams() const noexcept { return m_FlightParams; }
    void SetFlightCameraMode(FlightCameraMode mode) noexcept { m_FlightCameraMode = mode; }
    FlightCameraMode GetFlightCameraMode() const noexcept { return m_FlightCameraMode; }
    void SetManualControl(bool manual) noexcept { m_ManualFlightControl = manual; }
    bool IsManualControl() const noexcept { return m_ManualFlightControl; }
    void SetManualFlightInputs(float throttleDelta, float pitch, float roll, float yaw) noexcept;
    void UpdateFlightCamera(Scene& scene, float deltaTime);

    WorldModelMode GetMode() const noexcept { return m_Mode; }
    WorldModelSceneKind GetSceneKind() const noexcept { return m_SceneKind; }
    const WorldModelTelemetry& GetTelemetry() const noexcept { return m_Telemetry; }

private:
    void BuildBaseSceneAssets(Scene& scene);
    void BuildHalTejasAirbaseScene(Scene& scene);
    void SyncSnapshotToScene(Scene& scene, const rt::SceneSnapshot& snap);
    void SyncHalTejasSnapshotToScene(Scene& scene, const rt::SceneSnapshot& snap);
    void UpdateGhostTint(Scene& scene, float epistemicStd);
    void ApplyFlightParamsToEnv();
    std::array<float, 4> ComputeFallbackFbwAction(const float* enc28) const;

    WorldModelMode m_Mode = WorldModelMode::None;
    WorldModelSceneKind m_SceneKind = WorldModelSceneKind::RoverPusher3D;
    WorldModelTelemetry m_Telemetry{};

    // Live simulation + C++ ONNX runners
    std::unique_ptr<rt::VecEnvRunner> m_EnvRunner;
    std::unique_ptr<rt::OnnxWorldModelRunner> m_OnnxRunner;
    std::unique_ptr<rt::OnnxPolicyRunner> m_PilotRunner;
    std::vector<float> m_GhostState;
    uint64_t m_LiveStep = 0;
    uint64_t m_Seed = 2026ULL;
    int m_ReanchorEvery = 25;
    bool m_ShowGhost = true;

    // HAL Tejas flight state & airbase dynamic props
    bool m_LandingCommanded = false;
    bool m_ManualFlightControl = false;
    float m_ManualThrottle = 0.85f;
    std::array<float, 3> m_ManualStick{ 0.0f, 0.0f, 0.0f }; // pitch, roll, yaw
    FlightEnvParams m_FlightParams{};
    FlightCameraMode m_FlightCameraMode = FlightCameraMode::Chase;
    glm::vec3 m_SmoothCamPos{ -22.0f, 9.0f, -26.0f };
    glm::vec3 m_SmoothCamTarget{ 0.0f, 2.0f, 8.0f };
    bool m_CamInitialized = false;

    int32_t m_TejasRootEntity = -1;
    int32_t m_TejasGhostRootEntity = -1;
    std::vector<uint32_t> m_TejasGhostChildren;
    int32_t m_WindsockConeEntity = -1;
    int32_t m_RadarBarEntity = -1;
    std::array<int32_t, 4> m_PapiMatIndices{ -1, -1, -1, -1 };

    // Offline replay frames
    struct ReplayFrame {
        rt::SceneSnapshot snapshot;
        float gtReward = 0.0f;
        float predReward = 0.0f;
    };
    std::vector<ReplayFrame> m_ReplayFrames;

    // Mesh & Material handles inside Scene
    int32_t m_BoxMeshIdx = -1;
    int32_t m_CylinderMeshIdx = -1;
    int32_t m_SphereMeshIdx = -1;
    int32_t m_FloorMatIdx = -1;
    int32_t m_WallMatIdx = -1;
    int32_t m_RampMatIdx = -1;
    int32_t m_RoverMatIdx = -1;
    int32_t m_BlockMatIdx = -1;
    int32_t m_GoalMatIdx = -1;
    int32_t m_GhostMatIdx = -1;

    std::unordered_map<uint32_t, uint32_t> m_BodyToEntity;
    std::unordered_map<uint32_t, uint32_t> m_GhostBodyToEntity;
};

} // namespace RealityTransformer
