#include "worldmodel/WorldModelBridge.h"

#include "core/Logger.h"
#include "scene/BuiltinScenes.h"
#include "scene/ModelLoader.h"
#include "rt_sim/hal_tejas_env.hpp"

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

// Encode HalTejasFlight3D raw 26-D observation into 28-D 6D-rotation input
std::vector<float> EncodeTejasObs26To28(const float* raw26) {
    std::vector<float> enc(28u, 0.0f);
    std::copy_n(raw26 + 0, 3, enc.data() + 0);
    QuatToRot6D(raw26 + 3, enc.data() + 3);
    std::copy_n(raw26 + 7, 19, enc.data() + 9);
    return enc;
}

Mesh CreateTexturedQuadMesh(const std::string& name, float halfW, float halfL, float tileU, float tileV) {
    Mesh m;
    m.name = name;
    m.vertices = {
        Vertex{ {-halfW, 0.0f, -halfL}, {0.0f, 1.0f, 0.0f}, {0.0f,  0.0f} },
        Vertex{ { halfW, 0.0f, -halfL}, {0.0f, 1.0f, 0.0f}, {tileU, 0.0f} },
        Vertex{ { halfW, 0.0f,  halfL}, {0.0f, 1.0f, 0.0f}, {tileU, tileV} },
        Vertex{ {-halfW, 0.0f,  halfL}, {0.0f, 1.0f, 0.0f}, {0.0f,  tileV} },
    };
    m.indices = { 0, 2, 1, 0, 3, 2 };
    m.ComputeBounds();
    return m;
}

std::filesystem::path ResolveAssetFile(const std::string& relPath) {
    std::error_code ec;
    const std::array<std::filesystem::path, 4> roots = {
        std::filesystem::current_path(ec) / "build" / "bin" / "assets",
        std::filesystem::current_path(ec) / "assets",
        BuiltinScenes::ResolveDefaultAssetsRoot(),
        std::filesystem::current_path(ec) / "cpp" / "rt_renderer" / "assets"
    };
    for (const auto& root : roots) {
        if (root.empty()) continue;
        const auto candidate = root / relPath;
        if (std::filesystem::exists(candidate, ec)) {
            return candidate;
        }
    }
    return {};
}

int32_t TryLoadAlbedoTexture(Scene& scene, const std::filesystem::path& path) {
    if (path.empty()) {
        return -1;
    }
    auto tex = ModelLoader::LoadTextureSafe(path, /*srgb=*/true, /*flipVertically=*/true);
    if (!tex.has_value() || !tex->IsValid()) {
        return -1;
    }
    const int32_t idx = static_cast<int32_t>(scene.textures.size());
    scene.textures.push_back(std::move(*tex));
    return idx;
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
    m_SceneKind = WorldModelSceneKind::RoverPusher3D;
    m_Seed = seed;
    m_Telemetry = WorldModelTelemetry{};
    m_Telemetry.highFidelityRegime = highFidelity;
    m_PilotRunner.reset();

    BuildBaseSceneAssets(scene);
    scene.camera.SetNearFar(0.05f, 1000.0f);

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

void WorldModelBridge::BuildHalTejasAirbaseScene(Scene& scene) {
    scene.Clear();
    m_BodyToEntity.clear();
    m_GhostBodyToEntity.clear();
    m_TejasRootEntity = -1;
    m_TejasGhostRootEntity = -1;
    m_TejasGhostChildren.clear();
    m_WindsockConeEntity = -1;
    m_RadarBarEntity = -1;
    m_PapiMatIndices = { -1, -1, -1, -1 };

    // Crisp daytime high-altitude sky + long far clip plane for 4.5 km airbase
    scene.environment.type = EnvironmentType::ProceduralSky;
    scene.environment.skyZenithColor = { 0.12f, 0.34f, 0.76f };
    scene.environment.skyHorizonColor = { 0.72f, 0.84f, 0.96f };
    scene.environment.groundColor = { 0.16f, 0.22f, 0.12f };
    scene.environment.intensity = 1.15f;

    scene.camera.SetFovDegrees(52.0f);
    scene.camera.SetNearFar(0.25f, 8000.0f);
    scene.camera.SetMoveSpeed(45.0f);
    scene.camera.LookAt({ -20.0f, 8.5f, -24.0f }, { 0.0f, 2.2f, 8.0f });

    m_BoxMeshIdx = static_cast<int32_t>(scene.AddMesh(CreateUnitBoxMesh()));
    m_CylinderMeshIdx = static_cast<int32_t>(scene.AddMesh(CreateUnitCylinderMesh()));
    m_SphereMeshIdx = static_cast<int32_t>(scene.AddMesh(Mesh::CreateUVSphere(1.0f, 16u, 24u, "WM_UnitSphere")));

    // Load CC0 PBR airbase textures
    const int32_t grassTex = TryLoadAlbedoTexture(scene, ResolveAssetFile("airbase/textures/grass_albedo.jpg"));
    const int32_t runwayTex = TryLoadAlbedoTexture(scene, ResolveAssetFile("airbase/textures/runway_markings_albedo.png"));
    const int32_t threshTex = TryLoadAlbedoTexture(scene, ResolveAssetFile("airbase/textures/runway_threshold_albedo.png"));
    const int32_t concreteTex = TryLoadAlbedoTexture(scene, ResolveAssetFile("airbase/textures/concrete_albedo.jpg"));

    // 1. Airfield Grass Terrain (1600 m x 5600 m)
    Material grassMat;
    grassMat.name = "AirfieldGrass";
    grassMat.albedo = (grassTex >= 0) ? glm::vec3(0.85f, 0.90f, 0.82f) : glm::vec3(0.22f, 0.33f, 0.17f);
    grassMat.roughness = 0.94f;
    grassMat.metallic = 0.0f;
    grassMat.albedoTextureIndex = grassTex;
    if (grassTex >= 0) grassMat.flags |= MaterialFlags::HasAlbedoTexture;
    const int32_t grassMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(grassMat)));
    const int32_t grassQuadMesh = static_cast<int32_t>(scene.AddMesh(CreateTexturedQuadMesh("AirfieldTerrainMesh", 900.0f, 2800.0f, 90.0f, 280.0f)));
    const uint32_t terrainEnt = scene.CreateEntity("AirfieldTerrain", grassQuadMesh, grassMatIdx);
    scene.entities[terrainEnt].transform.SetPosition({ 0.0f, -0.06f, 2100.0f });

    // 2. Main Paved Runway (4,500 m x 48 m) with ICAO dashed markings + CC0 asphalt
    Material runwayMat;
    runwayMat.name = "RunwayAsphalt";
    runwayMat.albedo = (runwayTex >= 0) ? glm::vec3(1.0f) : glm::vec3(0.20f, 0.21f, 0.23f);
    runwayMat.roughness = 0.78f;
    runwayMat.metallic = 0.02f;
    runwayMat.albedoTextureIndex = runwayTex;
    if (runwayTex >= 0) runwayMat.flags |= MaterialFlags::HasAlbedoTexture;
    m_FloorMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(runwayMat)));
    const int32_t runwayQuadMesh = static_cast<int32_t>(scene.AddMesh(CreateTexturedQuadMesh("RunwayStripMesh", 24.0f, 2250.0f, 1.0f, 45.0f)));
    const uint32_t runwayEnt = scene.CreateEntity("MainRunway_09", runwayQuadMesh, m_FloorMatIdx);
    scene.entities[runwayEnt].transform.SetPosition({ 0.0f, 0.0f, 2130.0f });

    // Runway Threshold Piano-Key overlay at takeoff end (z = -20..+40)
    Material threshMat;
    threshMat.name = "RunwayThreshold";
    threshMat.albedo = (threshTex >= 0) ? glm::vec3(1.0f) : glm::vec3(0.85f);
    threshMat.roughness = 0.76f;
    threshMat.albedoTextureIndex = threshTex;
    if (threshTex >= 0) threshMat.flags |= MaterialFlags::HasAlbedoTexture;
    const int32_t threshMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(threshMat)));
    const int32_t threshMesh = static_cast<int32_t>(scene.AddMesh(CreateTexturedQuadMesh("RunwayThresholdMesh", 23.8f, 34.0f, 1.0f, 1.0f)));
    const uint32_t threshEnt = scene.CreateEntity("Threshold_09", threshMesh, threshMatIdx);
    scene.entities[threshEnt].transform.SetPosition({ 0.0f, 0.015f, -55.0f });

    // 3. Concrete Taxiway & Apron
    Material concreteMat;
    concreteMat.name = "AirbaseConcrete";
    concreteMat.albedo = (concreteTex >= 0) ? glm::vec3(0.95f) : glm::vec3(0.58f, 0.60f, 0.58f);
    concreteMat.roughness = 0.78f;
    concreteMat.albedoTextureIndex = concreteTex;
    if (concreteTex >= 0) concreteMat.flags |= MaterialFlags::HasAlbedoTexture;
    const int32_t concreteMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(concreteMat)));
    const int32_t apronMesh = static_cast<int32_t>(scene.AddMesh(CreateTexturedQuadMesh("ApronMesh", 45.0f, 220.0f, 6.0f, 28.0f)));
    const uint32_t apronEnt = scene.CreateEntity("TaxiwayApron", apronMesh, concreteMatIdx);
    scene.entities[apronEnt].transform.SetPosition({ -78.0f, 0.005f, 140.0f });

    // Taxiway connector links from apron to runway
    for (float tz : { -20.0f, 140.0f, 320.0f }) {
        const uint32_t conn = scene.CreateEntity("TaxiConnector", m_BoxMeshIdx, concreteMatIdx);
        scene.entities[conn].transform.SetPosition({ -40.0f, -0.02f, tz });
        scene.entities[conn].transform.SetScale({ 18.0f, 0.03f, 11.0f });
    }

    // 4. Airbase Hangars & ATC Control Tower
    Material hangarMetalMat;
    hangarMetalMat.name = "HangarSteel";
    hangarMetalMat.albedo = { 0.42f, 0.46f, 0.50f };
    hangarMetalMat.roughness = 0.45f;
    hangarMetalMat.metallic = 0.65f;
    const int32_t hangarMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(hangarMetalMat)));

    Material towerGlassMat;
    towerGlassMat.name = "TowerGlass";
    towerGlassMat.albedo = { 0.14f, 0.34f, 0.46f };
    towerGlassMat.roughness = 0.08f;
    towerGlassMat.metallic = 0.25f;
    const int32_t towerGlassIdx = static_cast<int32_t>(scene.AddMaterial(std::move(towerGlassMat)));

    Material orangeMat;
    orangeMat.name = "AviationOrange";
    orangeMat.albedo = { 0.96f, 0.34f, 0.06f };
    orangeMat.roughness = 0.48f;
    orangeMat.emissionColor = { 0.96f, 0.32f, 0.05f };
    orangeMat.emissionStrength = 0.25f;
    const int32_t orangeMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(orangeMat)));

    // 3 Fighter Hangars lined along the west apron
    for (int h = 0; h < 3; ++h) {
        const float hz = 25.0f + static_cast<float>(h) * 75.0f;
        const uint32_t body = scene.CreateEntity("FighterHangar_" + std::to_string(h), m_BoxMeshIdx, concreteMatIdx);
        scene.entities[body].transform.SetPosition({ -112.0f, 6.5f, hz });
        scene.entities[body].transform.SetScale({ 18.0f, 6.5f, 22.0f });
        const uint32_t roof = scene.CreateEntity("HangarRoof_" + std::to_string(h), m_BoxMeshIdx, hangarMatIdx);
        scene.entities[roof].transform.SetPosition({ -112.0f, 13.6f, hz });
        scene.entities[roof].transform.SetScale({ 19.2f, 0.8f, 23.0f });
    }

    // ATC Control Tower (x = -85, z = 250)
    const uint32_t shaft = scene.CreateEntity("ATC_Tower_Shaft", m_BoxMeshIdx, concreteMatIdx);
    scene.entities[shaft].transform.SetPosition({ -85.0f, 14.0f, 250.0f });
    scene.entities[shaft].transform.SetScale({ 5.2f, 14.0f, 5.2f });

    const uint32_t cab = scene.CreateEntity("ATC_Tower_Cab", m_BoxMeshIdx, towerGlassIdx);
    scene.entities[cab].transform.SetPosition({ -85.0f, 30.2f, 250.0f });
    scene.entities[cab].transform.SetScale({ 7.4f, 2.4f, 7.4f });

    const uint32_t cap = scene.CreateEntity("ATC_Tower_Roof", m_BoxMeshIdx, hangarMatIdx);
    scene.entities[cap].transform.SetPosition({ -85.0f, 33.0f, 250.0f });
    scene.entities[cap].transform.SetScale({ 8.2f, 0.55f, 8.2f });

    const uint32_t radar = scene.CreateEntity("ATC_Radar_Bar", m_BoxMeshIdx, orangeMatIdx);
    scene.entities[radar].transform.SetPosition({ -85.0f, 35.4f, 250.0f });
    scene.entities[radar].transform.SetScale({ 4.2f, 0.45f, 0.6f });
    m_RadarBarEntity = static_cast<int32_t>(radar);

    // 5. Live Wind-Reactive Windsock (east side of runway near takeoff roll)
    const uint32_t pole = scene.CreateEntity("Windsock_Pole", m_CylinderMeshIdx, hangarMatIdx);
    scene.entities[pole].transform.SetPosition({ 34.0f, 4.5f, 90.0f });
    scene.entities[pole].transform.SetScale({ 0.18f, 4.5f, 0.18f });

    const uint32_t sock = scene.CreateEntity("Windsock_Cone", m_CylinderMeshIdx, orangeMatIdx);
    scene.entities[sock].transform.SetPosition({ 34.0f, 8.7f, 90.0f });
    scene.entities[sock].transform.SetScale({ 0.55f, 2.4f, 0.55f });
    m_WindsockConeEntity = static_cast<int32_t>(sock);

    // 6. Emissive PAPI Approach Lights (4 units left of runway)
    for (int i = 0; i < 4; ++i) {
        Material pMat;
        pMat.name = "PAPI_Light_" + std::to_string(i);
        pMat.albedo = { 1.0f, 0.95f, 0.85f };
        pMat.emissionColor = { 1.0f, 0.92f, 0.78f };
        pMat.emissionStrength = 6.5f;
        pMat.roughness = 0.2f;
        m_PapiMatIndices[static_cast<size_t>(i)] = static_cast<int32_t>(scene.AddMaterial(std::move(pMat)));

        const uint32_t pEnt = scene.CreateEntity("PAPI_" + std::to_string(i), m_SphereMeshIdx, m_PapiMatIndices[static_cast<size_t>(i)]);
        scene.entities[pEnt].transform.SetPosition({ -29.0f - static_cast<float>(i) * 4.5f, 0.95f, 120.0f });
        scene.entities[pEnt].transform.SetScale({ 0.85f, 0.85f, 0.85f });
    }

    // Distance markers along the 4,500 m runway edges (every 300 m) for crisp visual speed cues
    Material markerMat;
    markerMat.name = "RunwayEdgeLight";
    markerMat.albedo = { 0.98f, 0.92f, 0.72f };
    markerMat.emissionColor = { 1.0f, 0.88f, 0.58f };
    markerMat.emissionStrength = 4.2f;
    const int32_t markerMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(markerMat)));
    for (float mz = 0.0f; mz <= 4200.0f; mz += 250.0f) {
        for (float mx : { -25.2f, 25.2f }) {
            const uint32_t mEnt = scene.CreateEntity("RunwayLight", m_BoxMeshIdx, markerMatIdx);
            scene.entities[mEnt].transform.SetPosition({ mx, 0.45f, mz });
            scene.entities[mEnt].transform.SetScale({ 0.35f, 0.45f, 0.35f });
        }
    }

    // 7. Translucent Uncertainty-Tinted Ghost Material for World Model Tejas Overlay
    Material ghostMat;
    ghostMat.name = "WorldModelGhost";
    ghostMat.albedo = { 0.12f, 0.94f, 0.98f };
    ghostMat.roughness = 0.12f;
    ghostMat.metallic = 0.05f;
    ghostMat.ior = 1.15f;
    ghostMat.transmission = 0.84f;
    ghostMat.emissionColor = { 0.08f, 0.88f, 0.96f };
    ghostMat.emissionStrength = 0.65f;
    m_GhostMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(ghostMat)));

    // 8. Load Real HAL Tejas 3D glTF Model (with PBR baseColor/metallicRoughness/normal textures!)
    const uint32_t tejasRoot = scene.CreateEntity("HAL_Tejas_Root", Entity::kInvalidIndex, Entity::kInvalidIndex);
    const uint32_t ghostRoot = scene.CreateEntity("HAL_Tejas_Ghost_Root", Entity::kInvalidIndex, Entity::kInvalidIndex);
    m_TejasRootEntity = static_cast<int32_t>(tejasRoot);
    m_TejasGhostRootEntity = static_cast<int32_t>(ghostRoot);

    const auto tejasGltfPath = ResolveAssetFile("models/hal_tejas/scene.gltf");
    bool gltfLoaded = false;
    if (!tejasGltfPath.empty()) {
        ModelLoadOptions opts;
        opts.loadGPUTextures = true;
        opts.flipGltfUVsToBottomLeft = true;
        // Shift local glTF origin so wheels (y=0) sit -1.55m below Jolt CG and delta-wing CG centers at z=0
        opts.rootTranslation = { 0.0f, -1.55f, -2.40f };
        opts.uniformScale = 1.0f;
        const auto loadRes = ModelLoader::LoadGltf(scene, tejasGltfPath, opts);
        if (loadRes.success && !loadRes.createdEntities.empty()) {
            gltfLoaded = true;
            // Parent top-level glTF nodes under HAL_Tejas_Root
            for (uint32_t childIdx : loadRes.createdEntities) {
                if (childIdx < scene.entities.size() && scene.entities[childIdx].parentIndex == Entity::kInvalidIndex) {
                    scene.SetEntityParent(childIdx, m_TejasRootEntity);
                }
            }
            // Clone the exact glTF node hierarchy under HAL_Tejas_Ghost_Root (preserving all Sketchfab/FBX
            // axis-conversion parent matrices while sharing the exact same GPU mesh handles!)
            std::unordered_map<uint32_t, uint32_t> srcToGhost;
            for (uint32_t srcIdx : loadRes.createdEntities) {
                if (srcIdx >= scene.entities.size()) continue;
                const auto& src = scene.entities[srcIdx];
                const int32_t gMat = (src.meshIndex != Entity::kInvalidIndex) ? m_GhostMatIdx : Entity::kInvalidIndex;
                const uint32_t gIdx = scene.CreateEntity(src.name + "_ghost", src.meshIndex, gMat);
                scene.entities[gIdx].transform = src.transform;
                srcToGhost[srcIdx] = gIdx;
                if (src.meshIndex != Entity::kInvalidIndex) {
                    m_TejasGhostChildren.push_back(gIdx);
                }
            }
            for (uint32_t srcIdx : loadRes.createdEntities) {
                if (srcIdx >= scene.entities.size()) continue;
                const uint32_t gIdx = srcToGhost[srcIdx];
                const int32_t srcParent = scene.entities[srcIdx].parentIndex;
                if (srcParent == m_TejasRootEntity || srcParent == Entity::kInvalidIndex) {
                    scene.SetEntityParent(gIdx, m_TejasGhostRootEntity);
                } else {
                    const auto pit = srcToGhost.find(static_cast<uint32_t>(srcParent));
                    if (pit != srcToGhost.end()) {
                        scene.SetEntityParent(gIdx, static_cast<int32_t>(pit->second));
                    } else {
                        scene.SetEntityParent(gIdx, m_TejasGhostRootEntity);
                    }
                }
            }
            Logger::Info("WorldModelBridge", "Loaded HAL Tejas glTF model (" +
                std::to_string(loadRes.createdEntities.size()) + " nodes) from " + tejasGltfPath.string());
        } else {
            Logger::Warn("WorldModelBridge", "Failed to load HAL Tejas glTF: " + loadRes.error);
        }
    }

    // Fallback geometric delta-wing jet if glTF asset is missing
    if (!gltfLoaded) {
        Material fallbackMat;
        fallbackMat.name = "HAL_Tejas_Fallback";
        fallbackMat.albedo = { 0.56f, 0.60f, 0.64f };
        fallbackMat.roughness = 0.35f;
        fallbackMat.metallic = 0.70f;
        const int32_t fbIdx = static_cast<int32_t>(scene.AddMaterial(std::move(fallbackMat)));
        const uint32_t body = scene.CreateEntity("HAL_Tejas_Fuselage", m_BoxMeshIdx, fbIdx);
        scene.entities[body].transform.SetScale({ 1.1f, 0.8f, 6.2f });
        scene.SetEntityParent(body, m_TejasRootEntity);
        const uint32_t wing = scene.CreateEntity("HAL_Tejas_DeltaWing", m_BoxMeshIdx, fbIdx);
        scene.entities[wing].transform.SetPosition({ 0.0f, -0.2f, -0.8f });
        scene.entities[wing].transform.SetScale({ 4.1f, 0.14f, 3.2f });
        scene.SetEntityParent(wing, m_TejasRootEntity);

        const uint32_t gBody = scene.CreateEntity("HAL_Tejas_Ghost_Fuselage", m_BoxMeshIdx, m_GhostMatIdx);
        scene.entities[gBody].transform.SetScale({ 1.1f, 0.8f, 6.2f });
        scene.SetEntityParent(gBody, m_TejasGhostRootEntity);
        m_TejasGhostChildren.push_back(gBody);
    }

    // Overhead sun light panel for crisp compute path tracer shadows
    Material sunMat;
    sunMat.name = "AirbaseSun";
    sunMat.albedo = { 1.0f, 0.98f, 0.92f };
    sunMat.emissionColor = { 1.0f, 0.96f, 0.88f };
    sunMat.emissionStrength = 14.0f;
    sunMat.flags = MaterialFlags::DoubleSided;
    const int32_t sunMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(sunMat)));
    const uint32_t sunEnt = scene.CreateEntity("SunLightPanel", m_BoxMeshIdx, sunMatIdx);
    scene.entities[sunEnt].transform.SetPosition({ 240.0f, 420.0f, 600.0f });
    scene.entities[sunEnt].transform.SetScale({ 65.0f, 4.0f, 65.0f });

    scene.UpdateTransforms();
    scene.MarkGeometryDirty();
    scene.MarkMaterialsDirty();
    scene.MarkEnvironmentDirty();
}

bool WorldModelBridge::InitHalTejasLive(
    Scene& scene,
    const std::filesystem::path& onnxWmPath,
    const std::filesystem::path& onnxPilotPath,
    bool highFidelity,
    uint64_t seed)
{
    m_Mode = WorldModelMode::LiveSimulation;
    m_SceneKind = WorldModelSceneKind::HalTejasFlight3D;
    m_Seed = seed;
    m_Telemetry = WorldModelTelemetry{};
    m_Telemetry.highFidelityRegime = highFidelity;
    m_LandingCommanded = false;
    m_ManualFlightControl = false;
    m_ManualThrottle = 0.85f;
    m_FlightCameraMode = FlightCameraMode::Chase;
    m_CamInitialized = false;

    m_FlightParams = FlightEnvParams{};
    m_FlightParams.enableGusts = highFidelity;
    m_FlightParams.windSpeedMps = highFidelity ? 5.0f : 0.0f;
    m_FlightParams.windDirDeg = 145.0f; // Gentle headwind + crosswind
    m_FlightParams.airDragScale = highFidelity ? 1.15f : 1.0f;
    m_FlightParams.groundFriction = highFidelity ? 0.55f : 0.65f;
    m_FlightParams.gravityY = -9.81f;

    BuildHalTejasAirbaseScene(scene);

    auto regime = highFidelity
        ? rt::PhysicsRegimeConfig::make_high_fidelity(/*randomize=*/false)
        : rt::PhysicsRegimeConfig::make_nominal();
    m_EnvRunner = std::make_unique<rt::VecEnvRunner>(rt::EnvKind::HalTejasFlight3D, 1, 1, regime);
    // In interactive Studio, jet cruises after takeoff until user clicks "Command Landing" (or presses L)
    m_EnvRunner->set_command_flag(-1, rt::TejasCommandFlag::AutoLandingTrigger, 0.0f);
    m_EnvRunner->set_command_flag(-1, rt::TejasCommandFlag::MixedApproachSpawns, 0.0f);
    ApplyFlightParamsToEnv();

    m_OnnxRunner.reset();
    if (!onnxWmPath.empty() && std::filesystem::exists(onnxWmPath)) {
        try {
            m_OnnxRunner = std::make_unique<rt::OnnxWorldModelRunner>(onnxWmPath.string(), 2);
            m_Telemetry.onnxLoaded = true;
            Logger::Info("WorldModelBridge", "Loaded HAL Tejas ONNX World Model: " + onnxWmPath.string());
        } catch (const std::exception& ex) {
            Logger::Warn("WorldModelBridge", std::string("HAL Tejas WM ONNX load failed: ") + ex.what());
        }
    }

    m_PilotRunner.reset();
    if (!onnxPilotPath.empty() && std::filesystem::exists(onnxPilotPath)) {
        try {
            m_PilotRunner = std::make_unique<rt::OnnxPolicyRunner>(onnxPilotPath.string(), 2);
            m_Telemetry.pilotOnnxLoaded = true;
            Logger::Info("WorldModelBridge", "Loaded HAL Tejas ONNX Neural Pilot: " + onnxPilotPath.string());
        } catch (const std::exception& ex) {
            Logger::Warn("WorldModelBridge", std::string("HAL Tejas Pilot ONNX load failed (using FBW fallback): ") + ex.what());
        }
    }

    ResetEpisode(scene, seed);
    return true;
}

void WorldModelBridge::ApplyFlightParamsToEnv() {
    if (!m_EnvRunner || m_SceneKind != WorldModelSceneKind::HalTejasFlight3D) {
        return;
    }
    auto cfg = m_Telemetry.highFidelityRegime
        ? rt::PhysicsRegimeConfig::make_high_fidelity(/*randomize=*/false)
        : rt::PhysicsRegimeConfig::make_nominal();
    constexpr float kDegToRad = 0.01745329252f;
    const float rad = m_FlightParams.windDirDeg * kDegToRad;
    cfg.wind_x = m_FlightParams.windSpeedMps * std::sin(rad);
    cfg.wind_y = 0.0f;
    cfg.wind_z = m_FlightParams.windSpeedMps * std::cos(rad);
    cfg.wind_gust_std = m_FlightParams.enableGusts ? (0.35f * m_FlightParams.windSpeedMps + 1.5f) : 0.0f;
    cfg.aero_drag_scale = m_FlightParams.airDragScale;
    cfg.base_friction = m_FlightParams.groundFriction;
    cfg.gravity_y = m_FlightParams.gravityY;
    m_EnvRunner->set_physics_regime(cfg);
}

void WorldModelBridge::SetLandingCommand(bool commandLanding) {
    m_LandingCommanded = commandLanding;
    m_Telemetry.landingCommanded = commandLanding;
    if (m_EnvRunner && m_SceneKind == WorldModelSceneKind::HalTejasFlight3D) {
        m_EnvRunner->set_command_flag(0, rt::TejasCommandFlag::LandingCommand, commandLanding ? 1.0f : 0.0f);
    }
}

void WorldModelBridge::SetFlightEnvParams(const FlightEnvParams& params) {
    m_FlightParams = params;
    ApplyFlightParamsToEnv();
}

void WorldModelBridge::SetManualFlightInputs(float throttleDelta, float pitch, float roll, float yaw) noexcept {
    m_ManualThrottle = std::clamp(m_ManualThrottle + throttleDelta, -1.0f, 1.0f);
    m_ManualStick = {
        std::clamp(pitch, -1.0f, 1.0f),
        std::clamp(roll, -1.0f, 1.0f),
        std::clamp(yaw, -1.0f, 1.0f)
    };
}

std::array<float, 4> WorldModelBridge::ComputeFallbackFbwAction(const float* enc28) const {
    // Clean C++ mirror of the classical fly-by-wire controller if no ONNX pilot is loaded
    const float x = enc28[0], alt = enc28[1];
    const glm::vec3 port(enc28[3], enc28[4], enc28[5]);
    const glm::vec3 up(enc28[6], enc28[7], enc28[8]);
    const glm::vec3 fwd = glm::cross(port, up);

    const float pitch = std::asin(std::clamp(fwd.y, -1.0f, 1.0f));
    const float roll = std::atan2(port.y, (std::abs(up.y) > 0.05f) ? up.y : 0.05f);
    const float yaw = std::atan2(fwd.x, (std::abs(fwd.z) > 0.05f) ? fwd.z : 0.05f);

    const float vx = enc28[9], vy = enc28[10];
    const float wx = enc28[12], wy = enc28[13], wz = enc28[14];
    const float airspeed = enc28[18];
    const bool onGround = enc28[22] > 0.5f;
    const bool landCmd = enc28[23] > 0.5f;
    const float tgtAlt = enc28[24];
    const float tgtSpd = enc28[25];

    const float desYaw = std::clamp(-0.012f * x - 0.015f * vx, -0.22f, 0.22f);
    const float uYaw = std::clamp(-2.2f * (desYaw - yaw) + 0.5f * wy, -1.0f, 1.0f);
    const float desRoll = onGround ? 0.0f : std::clamp(-0.015f * x - 0.02f * vx, -0.25f, 0.25f);
    const float uRoll = std::clamp(2.4f * (desRoll - roll) - 0.65f * wz, -1.0f, 1.0f);

    float uThr = 0.0f, uPitch = 0.0f;
    if (!landCmd) {
        if (onGround) {
            uThr = 1.0f;
            const float tgtPitch = (airspeed > 56.0f) ? 0.20f : 0.01f;
            uPitch = std::clamp(3.6f * (tgtPitch - pitch) + 0.8f * wx, -1.0f, 1.0f);
        } else {
            const float tgtVy = std::clamp(0.28f * (tgtAlt - alt), -6.0f, 12.0f);
            const float tgtPitch = std::clamp(0.08f + 0.030f * (tgtVy - vy), -0.20f, 0.30f);
            uPitch = std::clamp(3.8f * (tgtPitch - pitch) + 0.9f * wx, -1.0f, 1.0f);
            uThr = std::clamp(-0.15f + 0.06f * (tgtSpd - airspeed) + 0.04f * (tgtVy - vy), -0.8f, 1.0f);
        }
    } else {
        if (!onGround) {
            const float tgtVy = -std::clamp(0.18f * alt + 0.45f, 0.7f, 7.0f);
            const float flareBias = (alt < 12.0f) ? 0.12f : 0.04f;
            const float tgtPitch = std::clamp(flareBias + 0.036f * (tgtVy - vy), -0.18f, 0.24f);
            uPitch = std::clamp(4.0f * (tgtPitch - pitch) + 0.95f * wx, -1.0f, 1.0f);
            uThr = std::clamp(-0.35f + 0.045f * (tgtSpd - airspeed), -0.95f, 0.65f);
        } else {
            uThr = -1.0f;
            uPitch = std::clamp(-2.0f * pitch + 0.6f * wx, -0.4f, 0.4f);
        }
    }
    return { uThr, uPitch, uRoll, uYaw };
}

void WorldModelBridge::SetRegime(Scene& scene, bool highFidelity) {
    if (m_Mode != WorldModelMode::LiveSimulation || !m_EnvRunner) {
        return;
    }
    m_Telemetry.highFidelityRegime = highFidelity;
    if (m_SceneKind == WorldModelSceneKind::HalTejasFlight3D) {
        m_FlightParams.enableGusts = highFidelity;
        ApplyFlightParamsToEnv();
        ResetEpisode(scene, m_Seed);
        return;
    }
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
    m_LandingCommanded = false;
    m_Telemetry.landingCommanded = false;
    m_CamInitialized = false;

    if (m_SceneKind == WorldModelSceneKind::HalTejasFlight3D) {
        m_EnvRunner->set_command_flag(-1, rt::TejasCommandFlag::AutoLandingTrigger, 0.0f);
        m_EnvRunner->set_command_flag(-1, rt::TejasCommandFlag::MixedApproachSpawns, 0.0f);
        m_EnvRunner->set_command_flag(-1, rt::TejasCommandFlag::LandingCommand, 0.0f);
        ApplyFlightParamsToEnv();
        m_EnvRunner->reset(seed);
        m_GhostState = EncodeTejasObs26To28(m_EnvRunner->obs_data());

        rt::SceneSnapshot snap = m_EnvRunner->capture_snapshot(0);
        SyncHalTejasSnapshotToScene(scene, snap);
        m_Telemetry.stepIndex = snap.step_index;
        m_Telemetry.simTimeSec = snap.sim_time_sec;
        m_Telemetry.roverDriftM = 0.0f;
        m_Telemetry.epistemicStd = 0.0f;
        UpdateFlightCamera(scene, 0.1f);
        return;
    }

    m_EnvRunner->reset(seed);
    m_GhostState = EncodeRoverObs30To34(m_EnvRunner->obs_data());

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

    if (m_SceneKind == WorldModelSceneKind::HalTejasFlight3D) {
        const std::vector<float> curEnc28 = EncodeTejasObs26To28(m_EnvRunner->obs_data());
        if (m_LiveStep == 0 || (static_cast<int>(m_LiveStep) % m_ReanchorEvery == 0) || m_GhostState.size() != 28u) {
            m_GhostState = curEnc28;
        }
        // Keep ghost's command & wind channels synchronized with live interactive user inputs
        m_GhostState[15] = curEnc28[15];
        m_GhostState[16] = curEnc28[16];
        m_GhostState[17] = curEnc28[17];
        m_GhostState[23] = curEnc28[23];
        m_GhostState[24] = curEnc28[24];
        m_GhostState[25] = curEnc28[25];

        std::array<float, 4> action{};
        if (m_ManualFlightControl) {
            action = { m_ManualThrottle, m_ManualStick[0], m_ManualStick[1], m_ManualStick[2] };
        } else if (m_PilotRunner && curEnc28.size() == m_PilotRunner->obs_dim()) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto predAct = m_PilotRunner->act(curEnc28);
            const auto t1 = std::chrono::steady_clock::now();
            m_Telemetry.pilotLatencyMs = static_cast<float>(
                std::chrono::duration<double, std::milli>(t1 - t0).count());
            for (size_t i = 0; i < 4 && i < predAct.size(); ++i) {
                action[i] = std::clamp(predAct[i], -1.0f, 1.0f);
            }
        } else {
            action = ComputeFallbackFbwAction(curEnc28.data());
        }

        m_Telemetry.throttle01 = 0.5f * (action[0] + 1.0f);

        rt::WorldModelStepOutput wmPred{};
        bool hasPred = false;
        if (m_OnnxRunner && m_GhostState.size() == m_OnnxRunner->obs_dim()) {
            const auto t0 = std::chrono::steady_clock::now();
            wmPred = m_OnnxRunner->step(m_GhostState, action);
            const auto t1 = std::chrono::steady_clock::now();
            m_Telemetry.onnxLatencyMs = static_cast<float>(
                std::chrono::duration<double, std::milli>(t1 - t0).count());
            m_GhostState = wmPred.next_state_mean;
            m_Telemetry.predReward = wmPred.pred_reward;
            hasPred = true;
        }

        m_EnvRunner->step(action);
        ++m_LiveStep;

        const float* rawObs = m_EnvRunner->obs_data();
        m_Telemetry.gtReward = m_EnvRunner->reward_data()[0];
        m_Telemetry.altitudeAglM = rawObs[1];
        m_Telemetry.airspeedMps = rawObs[16];
        m_Telemetry.aoaDeg = rawObs[17] * 57.2957795f;
        m_Telemetry.verticalSpeedMps = rawObs[19];
        m_Telemetry.onGround = (rawObs[20] > 0.5f);
        m_Telemetry.landingCommanded = (rawObs[21] > 0.5f);
        m_Telemetry.groundSpeedMps = std::sqrt(rawObs[7] * rawObs[7] + rawObs[9] * rawObs[9]);
        m_Telemetry.flightPhase = static_cast<int>(std::lround(rawObs[25] * 5.0f));

        rt::SceneSnapshot snap = m_EnvRunner->capture_snapshot(0);
        if (hasPred) {
            rt::OnnxWorldModelRunner::decode_tejas_ghost(snap, wmPred, snap.world_model_ghosts);
        }

        SyncHalTejasSnapshotToScene(scene, snap);
        m_Telemetry.stepIndex = snap.step_index;
        m_Telemetry.simTimeSec = snap.sim_time_sec;
        return;
    }

    // RoverPusher3D live step
    if (m_LiveStep > 0 && (static_cast<int>(m_LiveStep) % m_ReanchorEvery == 0)) {
        m_GhostState = EncodeRoverObs30To34(m_EnvRunner->obs_data());
    }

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
    if (m_OnnxRunner && m_GhostState.size() == m_OnnxRunner->obs_dim()) {
        const auto t0 = std::chrono::steady_clock::now();
        wmPred = m_OnnxRunner->step(m_GhostState, action);
        const auto t1 = std::chrono::steady_clock::now();
        m_Telemetry.onnxLatencyMs = static_cast<float>(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
        m_GhostState = wmPred.next_state_mean;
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

void WorldModelBridge::SyncHalTejasSnapshotToScene(Scene& scene, const rt::SceneSnapshot& snap) {
    const rt::BodyPose* jetPose = nullptr;
    for (const auto& body : snap.ground_truth) {
        if (body.label == "hal_tejas") {
            jetPose = &body;
            break;
        }
    }

    if (jetPose != nullptr && m_TejasRootEntity >= 0 &&
        static_cast<size_t>(m_TejasRootEntity) < scene.entities.size()) {
        auto& tr = scene.entities[static_cast<size_t>(m_TejasRootEntity)].transform;
        const glm::vec3 pos(jetPose->pos[0], jetPose->pos[1], jetPose->pos[2]);
        const glm::quat rot(jetPose->quat[3], jetPose->quat[0], jetPose->quat[1], jetPose->quat[2]);
        tr.SetPosition(pos);
        tr.SetRotation(rot);
        m_Telemetry.jetPosition = pos;
        m_Telemetry.jetForward = glm::normalize(rot * glm::vec3(0.0f, 0.0f, 1.0f));
    }

    float maxStd = 0.0f;
    if (m_TejasGhostRootEntity >= 0 &&
        static_cast<size_t>(m_TejasGhostRootEntity) < scene.entities.size()) {
        const bool show = m_ShowGhost && !snap.world_model_ghosts.empty();
        for (uint32_t gIdx : m_TejasGhostChildren) {
            if (gIdx < scene.entities.size()) {
                scene.entities[gIdx].visible = show;
            }
        }
        if (show) {
            const auto& ghost = snap.world_model_ghosts[0];
            auto& gTr = scene.entities[static_cast<size_t>(m_TejasGhostRootEntity)].transform;
            gTr.SetPosition({ ghost.pred_pos[0], ghost.pred_pos[1] + 0.12f, ghost.pred_pos[2] });
            gTr.SetRotation(glm::quat(ghost.pred_quat[3], ghost.pred_quat[0], ghost.pred_quat[1], ghost.pred_quat[2]));
            if (jetPose != nullptr) {
                m_Telemetry.roverDriftM = Dist3(jetPose->pos, ghost.pred_pos);
            }
            maxStd = ghost.epistemic_std;
        }
    }
    m_Telemetry.epistemicStd = maxStd;
    if (!snap.world_model_ghosts.empty()) {
        UpdateGhostTint(scene, maxStd);
    }

    // Animate ATC rotating radar bar
    if (m_RadarBarEntity >= 0 && static_cast<size_t>(m_RadarBarEntity) < scene.entities.size()) {
        const float angle = static_cast<float>(snap.sim_time_sec) * 1.4f;
        scene.entities[static_cast<size_t>(m_RadarBarEntity)].transform.SetRotation(
            glm::angleAxis(angle, glm::vec3(0.0f, 1.0f, 0.0f)));
    }

    // Animate live wind-reactive windsock (points downwind & lifts with wind speed)
    if (m_WindsockConeEntity >= 0 && static_cast<size_t>(m_WindsockConeEntity) < scene.entities.size()) {
        constexpr float kDegToRad = 0.01745329252f;
        const float yawRad = m_FlightParams.windDirDeg * kDegToRad;
        const float inflate = std::clamp(m_FlightParams.windSpeedMps / 14.0f, 0.12f, 1.0f);
        const float droopPitch = 1.5707963f * (0.25f + 0.75f * inflate); // horizontal when strong wind, droops when calm
        const glm::quat qYaw = glm::angleAxis(yawRad, glm::vec3(0.0f, 1.0f, 0.0f));
        const glm::quat qTilt = glm::angleAxis(droopPitch, glm::vec3(1.0f, 0.0f, 0.0f));
        auto& sTr = scene.entities[static_cast<size_t>(m_WindsockConeEntity)].transform;
        const glm::vec3 offset = qYaw * glm::vec3(0.0f, 0.0f, 1.9f * inflate);
        sTr.SetPosition(glm::vec3(34.0f, 8.7f - 1.2f * (1.0f - inflate), 90.0f) + offset);
        sTr.SetRotation(qYaw * qTilt);
    }

    // Update PAPI approach lights (white = above glideslope, red = below glideslope)
    if (jetPose != nullptr) {
        const float distFromThresh = std::max(10.0f, std::abs(jetPose->pos[2] - 120.0f));
        const float glideDeg = std::atan2(std::max(0.0f, jetPose->pos[1]), distFromThresh) * 57.29578f;
        constexpr std::array<float, 4> kThresholds = { 2.5f, 3.0f, 3.5f, 4.0f };
        for (size_t i = 0; i < 4; ++i) {
            const int32_t mIdx = m_PapiMatIndices[i];
            if (mIdx >= 0 && static_cast<size_t>(mIdx) < scene.materials.size()) {
                const bool isWhite = (glideDeg >= kThresholds[i]);
                const glm::vec3 c = isWhite ? glm::vec3(1.0f, 0.96f, 0.86f) : glm::vec3(1.0f, 0.14f, 0.10f);
                scene.materials[static_cast<size_t>(mIdx)].albedo = c;
                scene.materials[static_cast<size_t>(mIdx)].emissionColor = c;
            }
        }
        scene.MarkMaterialsDirty();
    }

    scene.UpdateTransforms();
    scene.MarkGeometryDirty();
}

void WorldModelBridge::UpdateFlightCamera(Scene& scene, float deltaTime) {
    if (m_SceneKind != WorldModelSceneKind::HalTejasFlight3D ||
        m_FlightCameraMode == FlightCameraMode::FreeFly) {
        return;
    }

    const glm::vec3 pos = m_Telemetry.jetPosition;
    const glm::vec3 fwd = (glm::length(m_Telemetry.jetForward) > 1e-4f)
        ? glm::normalize(m_Telemetry.jetForward)
        : glm::vec3(0.0f, 0.0f, 1.0f);

    glm::vec3 desiredPos = m_SmoothCamPos;
    glm::vec3 desiredTarget = pos + fwd * 8.0f + glm::vec3(0.0f, 1.5f, 0.0f);

    if (m_FlightCameraMode == FlightCameraMode::Chase) {
        glm::vec3 horizFwd(fwd.x, 0.0f, fwd.z);
        if (glm::length(horizFwd) < 1e-4f) horizFwd = glm::vec3(0.0f, 0.0f, 1.0f);
        horizFwd = glm::normalize(horizFwd);
        desiredPos = pos - horizFwd * 25.0f + glm::vec3(0.0f, 7.2f, 0.0f);
        desiredPos.y = std::max(desiredPos.y, 2.2f);
    } else if (m_FlightCameraMode == FlightCameraMode::RunwayTower) {
        desiredPos = glm::vec3(-76.0f, 31.5f, 248.0f);
        desiredTarget = pos + glm::vec3(0.0f, 1.0f, 0.0f);
    } else if (m_FlightCameraMode == FlightCameraMode::Wingtip) {
        glm::quat jetRot(1.0f, 0.0f, 0.0f, 0.0f);
        if (m_TejasRootEntity >= 0 && static_cast<size_t>(m_TejasRootEntity) < scene.entities.size()) {
            jetRot = scene.entities[static_cast<size_t>(m_TejasRootEntity)].transform.GetRotation();
        }
        desiredPos = pos + jetRot * glm::vec3(-12.5f, 3.8f, -10.5f);
        desiredPos.y = std::max(desiredPos.y, 1.5f);
        desiredTarget = pos + jetRot * glm::vec3(0.0f, 0.6f, 10.0f);
    }

    const float alpha = m_CamInitialized ? std::clamp(deltaTime * 6.5f, 0.05f, 1.0f) : 1.0f;
    m_SmoothCamPos = glm::mix(m_SmoothCamPos, desiredPos, alpha);
    m_SmoothCamTarget = glm::mix(m_SmoothCamTarget, desiredTarget, alpha);
    m_CamInitialized = true;

    scene.camera.LookAt(m_SmoothCamPos, m_SmoothCamTarget);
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
    for (uint32_t gIdx : m_TejasGhostChildren) {
        if (gIdx < scene.entities.size()) {
            scene.entities[gIdx].visible = visible;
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
