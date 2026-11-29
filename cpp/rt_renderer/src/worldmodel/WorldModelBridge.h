#pragma once

#include "scene/Scene.h"

#include "rt_infer/world_model_runner.hpp"
#include "rt_sim/vec_env_runner.hpp"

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

struct WorldModelTelemetry {
    uint64_t stepIndex = 0;
    double simTimeSec = 0.0;
    float roverDriftM = 0.0f;
    float blockDriftM = 0.0f;
    float epistemicStd = 0.0f;
    float gtReward = 0.0f;
    float predReward = 0.0f;
    float onnxLatencyMs = 0.0f;
    uint32_t replayFrameIndex = 0;
    uint32_t replayFrameCount = 0;
    bool onnxLoaded = false;
    bool highFidelityRegime = true;
};

class WorldModelBridge {
public:
    WorldModelBridge() = default;

    // Mode A: Live headless Jolt simulation + C++ ONNX Runtime Ghost World Model overlay
    bool InitLive(
        Scene& scene,
        const std::filesystem::path& onnxModelPath,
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

    WorldModelMode GetMode() const noexcept { return m_Mode; }
    const WorldModelTelemetry& GetTelemetry() const noexcept { return m_Telemetry; }

private:
    void BuildBaseSceneAssets(Scene& scene);
    void SyncSnapshotToScene(Scene& scene, const rt::SceneSnapshot& snap);
    void UpdateGhostTint(Scene& scene, float epistemicStd);

    WorldModelMode m_Mode = WorldModelMode::None;
    WorldModelTelemetry m_Telemetry{};

    // Live simulation + C++ ONNX runner
    std::unique_ptr<rt::VecEnvRunner> m_EnvRunner;
    std::unique_ptr<rt::OnnxWorldModelRunner> m_OnnxRunner;
    std::vector<float> m_GhostState34;
    uint64_t m_LiveStep = 0;
    uint64_t m_Seed = 2026ULL;
    int m_ReanchorEvery = 25;
    bool m_ShowGhost = true;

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
