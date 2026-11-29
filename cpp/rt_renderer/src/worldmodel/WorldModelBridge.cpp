#include "worldmodel/WorldModelBridge.h"

#include "core/Logger.h"

#include <glm/gtc/quaternion.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>

namespace RealityTransformer {

namespace {

Mesh CreateUnitBoxMesh() {
    Mesh m;
    m.name = "WM_UnitBox";
    struct Face {
        glm::vec3 n;
        glm::vec3 p[4];
    };
    const std::array<Face, 6> faces = {{
        { { 0,  0,  1}, { {-1,-1, 1}, { 1,-1, 1}, { 1, 1, 1}, {-1, 1, 1} } },
        { { 0,  0, -1}, { { 1,-1,-1}, {-1,-1,-1}, {-1, 1,-1}, { 1, 1,-1} } },
        { { 1,  0,  0}, { { 1,-1, 1}, { 1,-1,-1}, { 1, 1,-1}, { 1, 1, 1} } },
        { {-1,  0,  0}, { {-1,-1,-1}, {-1,-1, 1}, {-1, 1, 1}, {-1, 1,-1} } },
        { { 0,  1,  0}, { {-1, 1, 1}, { 1, 1, 1}, { 1, 1,-1}, {-1, 1,-1} } },
        { { 0, -1,  0}, { {-1,-1,-1}, { 1,-1,-1}, { 1,-1, 1}, {-1,-1, 1} } },
    }};
    const glm::vec2 uvs[4] = { {0,0}, {1,0}, {1,1}, {0,1} };

    for (const auto& f : faces) {
        const uint32_t base = static_cast<uint32_t>(m.vertices.size());
        for (int i = 0; i < 4; ++i) {
            m.vertices.push_back(Vertex{ f.p[i], f.n, uvs[i] });
        }
        m.indices.push_back(base + 0);
        m.indices.push_back(base + 1);
        m.indices.push_back(base + 2);
        m.indices.push_back(base + 0);
        m.indices.push_back(base + 2);
        m.indices.push_back(base + 3);
    }
    m.ComputeBounds();
    return m;
}

Mesh CreateUnitCylinderMesh(uint32_t segments = 28u) {
    Mesh m;
    m.name = "WM_UnitCylinder";
    constexpr float kTwoPi = 6.28318530718f;

    // Side band
    for (uint32_t i = 0; i <= segments; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(segments);
        const float a = u * kTwoPi;
        const float c = std::cos(a);
        const float s = std::sin(a);
        m.vertices.push_back(Vertex{ {c, -1.0f, s}, {c, 0.0f, s}, {u, 0.0f} });
        m.vertices.push_back(Vertex{ {c,  1.0f, s}, {c, 0.0f, s}, {u, 1.0f} });
    }
    for (uint32_t i = 0; i < segments; ++i) {
        const uint32_t b = i * 2u;
        m.indices.push_back(b + 0);
        m.indices.push_back(b + 1);
        m.indices.push_back(b + 3);
        m.indices.push_back(b + 0);
        m.indices.push_back(b + 3);
        m.indices.push_back(b + 2);
    }

    // Top cap
    const uint32_t topCenter = static_cast<uint32_t>(m.vertices.size());
    m.vertices.push_back(Vertex{ {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.5f, 0.5f} });
    for (uint32_t i = 0; i <= segments; ++i) {
        const float a = (static_cast<float>(i) / static_cast<float>(segments)) * kTwoPi;
        const float c = std::cos(a);
        const float s = std::sin(a);
        m.vertices.push_back(Vertex{ {c, 1.0f, s}, {0.0f, 1.0f, 0.0f}, {c * 0.5f + 0.5f, s * 0.5f + 0.5f} });
    }
    for (uint32_t i = 0; i < segments; ++i) {
        m.indices.push_back(topCenter);
        m.indices.push_back(topCenter + 1u + i + 1u);
        m.indices.push_back(topCenter + 1u + i);
    }

    // Bottom cap
    const uint32_t botCenter = static_cast<uint32_t>(m.vertices.size());
    m.vertices.push_back(Vertex{ {0.0f, -1.0f, 0.0f}, {0.0f, -1.0f, 0.0f}, {0.5f, 0.5f} });
    for (uint32_t i = 0; i <= segments; ++i) {
        const float a = (static_cast<float>(i) / static_cast<float>(segments)) * kTwoPi;
        const float c = std::cos(a);
        const float s = std::sin(a);
        m.vertices.push_back(Vertex{ {c, -1.0f, s}, {0.0f, -1.0f, 0.0f}, {c * 0.5f + 0.5f, s * 0.5f + 0.5f} });
    }
    for (uint32_t i = 0; i < segments; ++i) {
        m.indices.push_back(botCenter);
        m.indices.push_back(botCenter + 1u + i);
        m.indices.push_back(botCenter + 1u + i + 1u);
    }

    m.ComputeBounds();
    return m;
}

// Convert xyzw quaternion -> 6D continuous rotation (first two columns of R)
void QuatToRot6D(const float* q, float* out6) {
    const float x = q[0], y = q[1], z = q[2], w = q[3];
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;

    // Column 0
    out6[0] = 1.0f - 2.0f * (yy + zz);
    out6[1] = 2.0f * (xy + wz);
    out6[2] = 2.0f * (xz - wy);
    // Column 1
    out6[3] = 2.0f * (xy - wz);
    out6[4] = 1.0f - 2.0f * (xx + zz);
    out6[5] = 2.0f * (yz + wx);
}

// Encode RoverPusher3D raw 30-D observation into 34-D 6D-rotation World Model input
std::vector<float> EncodeRoverObs30To34(const float* raw30) {
    std::vector<float> enc(34u, 0.0f);
    // rover_pos [0..2]
    std::copy_n(raw30 + 0, 3, enc.data() + 0);
    // rover_rot6d [3..8] from raw[3..6]
    QuatToRot6D(raw30 + 3, enc.data() + 3);
    // rover lin/ang vel + block pos [7..15] -> [9..17]
    std::copy_n(raw30 + 7, 9, enc.data() + 9);
    // block_rot6d [18..23] from raw[16..19]
    QuatToRot6D(raw30 + 16, enc.data() + 18);
    // block lin/ang vel + goal + dist [20..29] -> [24..33]
    std::copy_n(raw30 + 20, 10, enc.data() + 24);
    return enc;
}

rt::PrimitiveType ParseShapeName(const std::string& s) {
    if (s == "Cylinder") return rt::PrimitiveType::Cylinder;
    if (s == "Sphere") return rt::PrimitiveType::Sphere;
    if (s == "Capsule") return rt::PrimitiveType::Capsule;
    if (s == "Plane") return rt::PrimitiveType::Plane;
    return rt::PrimitiveType::Box;
}

float Dist3(const std::array<float, 3>& a, const std::array<float, 3>& b) {
    const float dx = a[0] - b[0];
    const float dy = a[1] - b[1];
    const float dz = a[2] - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

} // namespace

void WorldModelBridge::BuildBaseSceneAssets(Scene& scene) {
    scene.Clear();
    m_BodyToEntity.clear();
    m_GhostBodyToEntity.clear();

    scene.environment.type = EnvironmentType::ProceduralSky;
    scene.environment.skyZenithColor = { 0.10f, 0.18f, 0.36f };
    scene.environment.skyHorizonColor = { 0.55f, 0.65f, 0.78f };
    scene.environment.groundColor = { 0.08f, 0.09f, 0.11f };
    scene.environment.intensity = 0.85f;

    scene.camera.SetFovDegrees(48.0f);
    scene.camera.LookAt({ -4.8f, 4.6f, -5.2f }, { 0.2f, 0.4f, 0.8f });

    m_BoxMeshIdx = static_cast<int32_t>(scene.AddMesh(CreateUnitBoxMesh()));
    m_CylinderMeshIdx = static_cast<int32_t>(scene.AddMesh(CreateUnitCylinderMesh()));
    m_SphereMeshIdx = static_cast<int32_t>(scene.AddMesh(Mesh::CreateUVSphere(1.0f, 16u, 24u, "WM_UnitSphere")));

    Material floorMat;
    floorMat.name = "ArenaFloor";
    floorMat.albedo = { 0.22f, 0.24f, 0.28f };
    floorMat.roughness = 0.52f;
    floorMat.metallic = 0.08f;
    m_FloorMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(floorMat)));

    Material wallMat;
    wallMat.name = "ArenaWall";
    wallMat.albedo = { 0.52f, 0.50f, 0.47f };
    wallMat.roughness = 0.85f;
    wallMat.metallic = 0.0f;
    m_WallMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(wallMat)));

    Material rampMat;
    rampMat.name = "SteelRamp";
    rampMat.albedo = { 0.48f, 0.52f, 0.58f };
    rampMat.roughness = 0.32f;
    rampMat.metallic = 0.72f;
    m_RampMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(rampMat)));

    Material roverMat;
    roverMat.name = "RoverChassis";
    roverMat.albedo = { 0.14f, 0.46f, 0.92f };
    roverMat.roughness = 0.22f;
    roverMat.metallic = 0.82f;
    m_RoverMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(roverMat)));

    Material blockMat;
    blockMat.name = "TargetBlock";
    blockMat.albedo = { 0.92f, 0.42f, 0.14f };
    blockMat.roughness = 0.44f;
    blockMat.metallic = 0.05f;
    m_BlockMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(blockMat)));

    Material goalMat;
    goalMat.name = "GoalZone";
    goalMat.albedo = { 0.12f, 0.92f, 0.42f };
    goalMat.roughness = 0.30f;
    goalMat.emissionColor = { 0.12f, 0.95f, 0.45f };
    goalMat.emissionStrength = 3.2f;
    m_GoalMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(goalMat)));

    Material ghostMat;
    ghostMat.name = "WorldModelGhost";
    ghostMat.albedo = { 0.15f, 0.95f, 0.98f };
    ghostMat.roughness = 0.08f;
    ghostMat.metallic = 0.0f;
    ghostMat.ior = 1.15f;
    ghostMat.transmission = 0.88f;
    ghostMat.emissionColor = { 0.08f, 0.90f, 0.95f };
    ghostMat.emissionStrength = 0.45f;
    m_GhostMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(ghostMat)));

    // Overhead studio softbox area light for crisp Monte Carlo shadows & specular highlights
    Material lightMat;
    lightMat.name = "StudioSoftboxLight";
    lightMat.albedo = { 1.0f, 0.98f, 0.94f };
    lightMat.roughness = 1.0f;
    lightMat.emissionColor = { 1.0f, 0.96f, 0.90f };
    lightMat.emissionStrength = 7.5f;
    lightMat.flags = MaterialFlags::DoubleSided;
    const int32_t lightMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(lightMat)));

    const uint32_t lightEnt = scene.CreateEntity("StudioSoftbox", m_BoxMeshIdx, lightMatIdx);
    scene.entities[lightEnt].transform.SetPosition({ 0.0f, 7.0f, 0.5f });
    scene.entities[lightEnt].transform.SetScale({ 3.2f, 0.06f, 3.2f });
}

bool WorldModelBridge::InitLive(
    Scene& scene,
    const std::filesystem::path& onnxModelPath,
    bool highFidelity,
    uint64_t seed)
{
    m_Mode = WorldModelMode::LiveSimulation;
    m_Seed = seed;
    m_Telemetry = WorldModelTelemetry{};
    m_Telemetry.highFidelityRegime = highFidelity;

    BuildBaseSceneAssets(scene);

    const auto regime = highFidelity
        ? rt::PhysicsRegimeConfig::make_high_fidelity(/*randomize=*/false)
        : rt::PhysicsRegimeConfig::make_nominal();
    m_EnvRunner = std::make_unique<rt::VecEnvRunner>(rt::EnvKind::RoverPusher3D, 1, 1, regime);

    m_OnnxRunner.reset();
    if (!onnxModelPath.empty() && std::filesystem::exists(onnxModelPath)) {
        try {
            m_OnnxRunner = std::make_unique<rt::OnnxWorldModelRunner>(onnxModelPath.string(), 2);
            m_Telemetry.onnxLoaded = true;
            Logger::Info("WorldModelBridge", "Loaded ONNX World Model: " + onnxModelPath.string());
        } catch (const std::exception& ex) {
            Logger::Warn("WorldModelBridge", std::string("ONNX model load failed (running ground-truth only): ") + ex.what());
        }
    }

    ResetEpisode(scene, seed);
    return true;
}

void WorldModelBridge::SetRegime(Scene& scene, bool highFidelity) {
    if (m_Mode != WorldModelMode::LiveSimulation || !m_EnvRunner) {
        return;
    }
    m_Telemetry.highFidelityRegime = highFidelity;
    const auto regime = highFidelity
        ? rt::PhysicsRegimeConfig::make_high_fidelity(/*randomize=*/false)
        : rt::PhysicsRegimeConfig::make_nominal();
    m_EnvRunner->set_physics_regime(regime);
    ResetEpisode(scene, m_Seed);
}

void WorldModelBridge::ResetEpisode(Scene& scene, uint64_t seed) {
    if (m_Mode != WorldModelMode::LiveSimulation || !m_EnvRunner) {
        return;
    }
    m_Seed = seed;
    m_LiveStep = 0;
    m_EnvRunner->reset(seed);
    m_GhostState34 = EncodeRoverObs30To34(m_EnvRunner->obs_data());

    rt::SceneSnapshot snap = m_EnvRunner->capture_snapshot(0);
    SyncSnapshotToScene(scene, snap);
    m_Telemetry.stepIndex = snap.step_index;
    m_Telemetry.simTimeSec = snap.sim_time_sec;
    m_Telemetry.roverDriftM = 0.0f;
    m_Telemetry.blockDriftM = 0.0f;
    m_Telemetry.epistemicStd = 0.0f;
}

void WorldModelBridge::StepLive(Scene& scene) {
    if (m_Mode != WorldModelMode::LiveSimulation || !m_EnvRunner) {
        return;
    }

    // Re-anchor ghost to ground truth every m_ReanchorEvery steps
    if (m_LiveStep > 0 && (static_cast<int>(m_LiveStep) % m_ReanchorEvery == 0)) {
        m_GhostState34 = EncodeRoverObs30To34(m_EnvRunner->obs_data());
    }

    // Smooth exploratory steering-and-push action driving rover toward the movable block
    const float* rawObs = m_EnvRunner->obs_data();
    const float rx = rawObs[0], rz = rawObs[2];
    const float bx = rawObs[13], bz = rawObs[15];
    const float toBlockX = bx - rx;
    const float toBlockZ = bz - rz;
    const float desiredYaw = std::atan2(toBlockX, toBlockZ);
    const float qx = rawObs[3], qy = rawObs[4], qz = rawObs[5], qw = rawObs[6];
    const float curYaw = std::atan2(2.0f * (qw * qy + qx * qz), 1.0f - 2.0f * (qy * qy + qz * qz));
    float yawErr = desiredYaw - curYaw;
    while (yawErr > 3.1415926f) yawErr -= 6.2831853f;
    while (yawErr < -3.1415926f) yawErr += 6.2831853f;

    const std::array<float, 2> action = {
        0.78f,
        std::clamp(yawErr * 1.4f, -1.0f, 1.0f)
    };

    rt::WorldModelStepOutput wmPred{};
    bool hasPred = false;
    if (m_OnnxRunner && m_GhostState34.size() == m_OnnxRunner->obs_dim()) {
        const auto t0 = std::chrono::steady_clock::now();
        wmPred = m_OnnxRunner->step(m_GhostState34, action);
        const auto t1 = std::chrono::steady_clock::now();
        m_Telemetry.onnxLatencyMs = static_cast<float>(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
        m_GhostState34 = wmPred.next_state_mean;
        m_Telemetry.predReward = wmPred.pred_reward;
        hasPred = true;
    }

    m_EnvRunner->step(action);
    ++m_LiveStep;

    m_Telemetry.gtReward = m_EnvRunner->reward_data()[0];
    rt::SceneSnapshot snap = m_EnvRunner->capture_snapshot(0);
    if (hasPred) {
        rt::OnnxWorldModelRunner::decode_rover_ghosts(snap, wmPred, snap.world_model_ghosts);
    }

    SyncSnapshotToScene(scene, snap);
    m_Telemetry.stepIndex = snap.step_index;
    m_Telemetry.simTimeSec = snap.sim_time_sec;
}

bool WorldModelBridge::InitReplay(
    Scene& scene,
    const std::filesystem::path& trajectoryJsonPath)
{
    std::ifstream ifs(trajectoryJsonPath);
    if (!ifs) {
        Logger::Error("WorldModelBridge", "Failed to open replay JSON: " + trajectoryJsonPath.string());
        return false;
    }

    nlohmann::json doc;
    try {
        ifs >> doc;
    } catch (const std::exception& ex) {
        Logger::Error("WorldModelBridge", std::string("Invalid replay JSON: ") + ex.what());
        return false;
    }

    if (!doc.contains("frames") || !doc["frames"].is_array() || doc["frames"].empty()) {
        Logger::Error("WorldModelBridge", "Replay JSON has no frames array");
        return false;
    }

    m_Mode = WorldModelMode::OfflineReplay;
    m_ReplayFrames.clear();
    m_Telemetry = WorldModelTelemetry{};
    m_Telemetry.highFidelityRegime = (doc.value("regime", "high_fidelity") != "nominal");

    for (const auto& jf : doc["frames"]) {
        ReplayFrame rf{};
        rf.snapshot.step_index = jf.value("step_index", 0ULL);
        rf.snapshot.sim_time_sec = jf.value("sim_time_sec", 0.0);
        rf.gtReward = jf.value("gt_reward", 0.0f);
        rf.predReward = jf.value("pred_reward", 0.0f);

        if (jf.contains("ground_truth")) {
            for (const auto& jb : jf["ground_truth"]) {
                rt::BodyPose b{};
                b.body_id = jb.value("body_id", 0u);
                b.label = jb.value("label", "");
                b.shape = ParseShapeName(jb.value("shape", "Box"));
                b.is_static = jb.value("is_static", false) ? 1u : 0u;
                for (size_t i = 0; i < 3; ++i) {
                    b.half_extents[i] = jb["half_extents"][i].get<float>();
                    b.pos[i] = jb["pos"][i].get<float>();
                }
                for (size_t i = 0; i < 4; ++i) {
                    b.quat[i] = jb["quat"][i].get<float>();
                }
                rf.snapshot.ground_truth.push_back(std::move(b));
            }
        }
        if (jf.contains("world_model_ghosts")) {
            for (const auto& jg : jf["world_model_ghosts"]) {
                rt::GhostBodyPose g{};
                g.body_id = jg.value("body_id", 0u);
                g.epistemic_std = jg.value("epistemic_std", 0.0f);
                for (size_t i = 0; i < 3; ++i) {
                    g.pred_pos[i] = jg["pred_pos"][i].get<float>();
                }
                for (size_t i = 0; i < 4; ++i) {
                    g.pred_quat[i] = jg["pred_quat"][i].get<float>();
                }
                rf.snapshot.world_model_ghosts.push_back(g);
            }
        }
        m_ReplayFrames.push_back(std::move(rf));
    }

    BuildBaseSceneAssets(scene);
    m_Telemetry.replayFrameCount = static_cast<uint32_t>(m_ReplayFrames.size());
    // Default to a mid-trajectory frame where the rover is in motion & ghost overlay is visible
    const uint32_t defaultFrame = std::min<uint32_t>(20u, m_Telemetry.replayFrameCount - 1u);
    SetReplayFrame(scene, defaultFrame);
    Logger::Info("WorldModelBridge", "Loaded replay trajectory (" + std::to_string(m_ReplayFrames.size()) + " frames)");
    return true;
}

void WorldModelBridge::SetReplayFrame(Scene& scene, uint32_t frameIdx) {
    if (m_Mode != WorldModelMode::OfflineReplay || m_ReplayFrames.empty()) {
        return;
    }
    const uint32_t clamped = std::min<uint32_t>(frameIdx, static_cast<uint32_t>(m_ReplayFrames.size() - 1u));
    const auto& rf = m_ReplayFrames[clamped];
    m_Telemetry.replayFrameIndex = clamped;
    m_Telemetry.stepIndex = rf.snapshot.step_index;
    m_Telemetry.simTimeSec = rf.snapshot.sim_time_sec;
    m_Telemetry.gtReward = rf.gtReward;
    m_Telemetry.predReward = rf.predReward;
    SyncSnapshotToScene(scene, rf.snapshot);
}

void WorldModelBridge::SetGhostVisible(Scene& scene, bool visible) {
    m_ShowGhost = visible;
    for (const auto& [bodyId, entIdx] : m_GhostBodyToEntity) {
        (void)bodyId;
        if (entIdx < scene.entities.size()) {
            scene.entities[entIdx].visible = visible;
        }
    }
    scene.MarkGeometryDirty();
}

void WorldModelBridge::UpdateGhostTint(Scene& scene, float epistemicStd) {
    if (m_GhostMatIdx < 0 || static_cast<size_t>(m_GhostMatIdx) >= scene.materials.size()) {
        return;
    }
    // Map epistemic uncertainty [0.002 .. 0.08] -> Cyan (confident) -> Amber -> Magenta (uncertain)
    const float t = std::clamp((epistemicStd - 0.002f) / 0.075f, 0.0f, 1.0f);
    glm::vec3 col;
    if (t < 0.5f) {
        col = glm::mix(glm::vec3(0.08f, 0.92f, 0.96f), glm::vec3(1.0f, 0.72f, 0.10f), t * 2.0f);
    } else {
        col = glm::mix(glm::vec3(1.0f, 0.72f, 0.10f), glm::vec3(1.0f, 0.16f, 0.65f), (t - 0.5f) * 2.0f);
    }
    auto& mat = scene.materials[static_cast<size_t>(m_GhostMatIdx)];
    mat.albedo = col;
    mat.emissionColor = col;
    scene.MarkMaterialsDirty();
}

void WorldModelBridge::SyncSnapshotToScene(Scene& scene, const rt::SceneSnapshot& snap) {
    auto selectMesh = [this](rt::PrimitiveType shape) -> int32_t {
        switch (shape) {
            case rt::PrimitiveType::Cylinder: return m_CylinderMeshIdx;
            case rt::PrimitiveType::Sphere:
            case rt::PrimitiveType::Capsule:  return m_SphereMeshIdx;
            case rt::PrimitiveType::Box:
            case rt::PrimitiveType::Plane:
            default:                          return m_BoxMeshIdx;
        }
    };

    auto selectMat = [this](const std::string& label) -> int32_t {
        if (label == "arena_floor") return m_FloorMatIdx;
        if (label == "ramp") return m_RampMatIdx;
        if (label == "rover") return m_RoverMatIdx;
        if (label == "target_block") return m_BlockMatIdx;
        if (label == "goal_zone") return m_GoalMatIdx;
        return m_WallMatIdx;
    };

    std::unordered_map<uint32_t, const rt::BodyPose*> gtById;
    for (const auto& body : snap.ground_truth) {
        gtById[body.body_id] = &body;
        auto it = m_BodyToEntity.find(body.body_id);
        uint32_t entIdx = 0u;
        if (it == m_BodyToEntity.end()) {
            entIdx = scene.CreateEntity(
                body.label.empty() ? ("Body_" + std::to_string(body.body_id)) : body.label,
                selectMesh(body.shape),
                selectMat(body.label));
            m_BodyToEntity[body.body_id] = entIdx;
        } else {
            entIdx = it->second;
        }

        auto& tr = scene.entities[entIdx].transform;
        tr.SetPosition({ body.pos[0], body.pos[1], body.pos[2] });
        // GLM quat constructor order is (w, x, y, z)
        tr.SetRotation(glm::quat(body.quat[3], body.quat[0], body.quat[1], body.quat[2]));
        tr.SetScale({ body.half_extents[0], body.half_extents[1], body.half_extents[2] });
    }

    float maxStd = 0.0f;
    for (const auto& ghost : snap.world_model_ghosts) {
        const auto gtIt = gtById.find(ghost.body_id);
        if (gtIt == gtById.end()) {
            continue;
        }
        const rt::BodyPose* gtBody = gtIt->second;
        auto it = m_GhostBodyToEntity.find(ghost.body_id);
        uint32_t entIdx = 0u;
        if (it == m_GhostBodyToEntity.end()) {
            entIdx = scene.CreateEntity(
                gtBody->label + "_ghost",
                selectMesh(gtBody->shape),
                m_GhostMatIdx);
            m_GhostBodyToEntity[ghost.body_id] = entIdx;
        } else {
            entIdx = it->second;
        }

        scene.entities[entIdx].visible = m_ShowGhost;
        auto& tr = scene.entities[entIdx].transform;
        // Slight holographic hover & scale offset so both ground-truth solid body and
        // translucent World Model prediction are clearly legible side-by-side
        tr.SetPosition({ ghost.pred_pos[0], ghost.pred_pos[1] + 0.08f, ghost.pred_pos[2] });
        tr.SetRotation(glm::quat(ghost.pred_quat[3], ghost.pred_quat[0], ghost.pred_quat[1], ghost.pred_quat[2]));
        tr.SetScale({
            gtBody->half_extents[0] * 1.02f,
            gtBody->half_extents[1] * 0.35f,
            gtBody->half_extents[2] * 1.02f
        });

        const float drift = Dist3(gtBody->pos, ghost.pred_pos);
        if (gtBody->label == "rover") {
            m_Telemetry.roverDriftM = drift;
        } else if (gtBody->label == "target_block") {
            m_Telemetry.blockDriftM = drift;
        }
        maxStd = std::max(maxStd, ghost.epistemic_std);
    }

    m_Telemetry.epistemicStd = maxStd;
    if (!snap.world_model_ghosts.empty()) {
        UpdateGhostTint(scene, maxStd);
    }

    scene.UpdateTransforms();
    scene.MarkGeometryDirty();
}

} // namespace RealityTransformer
