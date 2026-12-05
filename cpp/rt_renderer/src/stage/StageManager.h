#pragma once

#include "scene/Scene.h"

#include "rt_usd/state_bridge.hpp"
#include "rt_usd/usd_types.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>

namespace RealityTransformer {

enum class PoseDriveOwner : uint8_t {
    User = 0,
    JoltSimulation = 1,
    PythonStateBridge = 2
};

struct StateBridgeStatus {
    bool running = false;
    bool activeStream = false;
    std::string bindHost = "127.0.0.1";
    uint16_t port = rt::usd::kDefaultBridgePort;
    uint64_t packetsReceived = 0;
    uint64_t lastStepIndex = 0;
    double lastSimTimeSec = 0.0;
    std::string lastSourceName;
    std::string lastError;
};

class StageManager {
public:
    StageManager() = default;

    // Build/refresh a live OpenUSD Stage representation from all prims currently in Viewport Scene.
    void CaptureStageFromScene(const Scene& scene, const std::string& stageLabel = "ViewportStage");

    // Lightweight per-frame sync of live Scene transforms into mapped UsdStage prims (e.g. during Jolt live sim).
    void SyncLiveTransformsFromScene(const Scene& scene);

    // Load a flattened .usda file into both m_Stage and Viewport Scene (applying FrameTransform Z-up -> Y-up).
    bool LoadStageFromUsda(Scene& scene, const std::filesystem::path& path, std::string* outError = nullptr);

    // Sync latest Viewport transforms & materials back to m_Stage and export #usda 1.0 to disk.
    bool SaveStageToUsda(const Scene& scene, const std::filesystem::path& path, std::string* outError = nullptr);

    // Create a clean empty /World stage in both m_Stage and Scene.
    void NewEmptyStage(Scene& scene);

    // Two-way interactive editing from StagePanel -> Scene + UsdStage
    void SetPrimVisible(Scene& scene, uint32_t primIdx, bool visible);
    void SetPrimLocalTransformCanonical(
        Scene& scene,
        uint32_t primIdx,
        const glm::vec3& posY,
        const glm::vec3& eulerDegY,
        const glm::vec3& scaleY);

    // Query canonical Y-up local transform for StagePanel inspector
    bool GetPrimLocalTransformCanonical(
        const Scene& scene,
        uint32_t primIdx,
        glm::vec3& outPosY,
        glm::vec3& outEulerDegY,
        glm::vec3& outScaleY) const;

    int32_t FindSceneMaterialIndexForPrim(uint32_t primIdx) const;
    int32_t FindSceneEntityIndexForPrim(uint32_t primIdx) const;

    // External Python / MuJoCo / Isaac Sim UDP State Bridge
    bool StartStateBridge(const std::string& bindHost, uint16_t port, std::string* outError = nullptr);
    void StopStateBridge();
    bool PollStateBridge(Scene& scene, double nowSec);

    const rt::usd::UsdStage& GetStage() const noexcept { return m_Stage; }
    const StateBridgeStatus& GetBridgeStatus() const noexcept { return m_BridgeStatus; }
    const std::string& GetStageLabel() const noexcept { return m_StageLabel; }
    bool IsExternalUsdaActive() const noexcept { return m_ExternalUsdaActive; }
    void SetExternalUsdaActive(bool external) noexcept { m_ExternalUsdaActive = external; }

private:
    void UpdateBridgeGhostTint(Scene& scene, float epistemicStd);

    rt::usd::UsdStage m_Stage;
    rt::usd::StateBridgeServer m_BridgeServer;
    StateBridgeStatus m_BridgeStatus{};
    double m_LastBridgePacketWallSec = -100.0;

    std::string m_StageLabel = "ViewportStage";
    bool m_ExternalUsdaActive = false;

    std::unordered_map<std::string, uint32_t> m_PrimToEntity;
    std::unordered_map<std::string, uint32_t> m_PrimToGhostEntity;
    std::unordered_map<std::string, int32_t> m_MatPathToSceneIdx;
    int32_t m_BridgeGhostMatIdx = -1;
};

} // namespace RealityTransformer
