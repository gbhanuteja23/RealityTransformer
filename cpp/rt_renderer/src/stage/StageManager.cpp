#include "stage/StageManager.h"

#include "core/Logger.h"
#include "rt_usd/frame_transform.hpp"
#include "rt_usd/usda_io.hpp"

#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <unordered_set>

namespace RealityTransformer {

namespace {

std::string SanitizePrimName(const std::string& raw, const std::string& fallback) {
    std::string out;
    out.reserve(raw.size() + 2);
    for (char c : raw) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        return fallback;
    }
    if (std::isdigit(static_cast<unsigned char>(out[0]))) {
        out.insert(out.begin(), '_');
    }
    return out;
}

Mesh MakeUnitBoxMesh(const std::string& name = "USD_Cube") {
    Mesh m;
    m.name = name;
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
    m.sourceDesc.type = MeshSourceType::ProceduralBox;
    m.ComputeBounds();
    return m;
}

Mesh MakeUnitCylinderMesh(uint32_t segments = 28u, const std::string& name = "USD_Cylinder") {
    Mesh m;
    m.name = name;
    constexpr float kTwoPi = 6.28318530718f;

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

Mesh MakeUsdMeshTriangulated(
    const rt::usd::UsdPrim& prim,
    rt::usd::UpAxis stageAxis,
    float metersPerUnit)
{
    Mesh m;
    m.name = "USD_Mesh_" + prim.name;
    const auto& src = prim.mesh;
    if (src.points.empty() || src.face_vertex_counts.empty()) {
        return m;
    }

    auto toPoint = [&](const std::array<float, 3>& p) -> glm::vec3 {
        const auto c = rt::usd::FrameTransform::ToCanonicalPos(p, stageAxis, metersPerUnit);
        return glm::vec3(c[0], c[1], c[2]);
    };

    auto toNormal = [&](const std::array<float, 3>& n) -> glm::vec3 {
        const auto c = rt::usd::FrameTransform::ToCanonicalPos(n, stageAxis, 1.0f);
        glm::vec3 v(c[0], c[1], c[2]);
        const float len = glm::length(v);
        return (len > 1e-6f) ? (v / len) : glm::vec3(0.0f, 1.0f, 0.0f);
    };

    // Guardrail 3: handle faceVarying, vertex, uniform, and constant normals accurately during fan triangulation
    size_t idxCursor = 0;
    for (size_t faceIdx = 0; faceIdx < src.face_vertex_counts.size(); ++faceIdx) {
        const int32_t count = src.face_vertex_counts[faceIdx];
        if (count < 3 || idxCursor + static_cast<size_t>(count) > src.face_vertex_indices.size()) {
            idxCursor += static_cast<size_t>(std::max(0, count));
            continue;
        }

        // Compute flat face normal fallback
        const int32_t i0 = src.face_vertex_indices[idxCursor + 0];
        const int32_t i1 = src.face_vertex_indices[idxCursor + 1];
        const int32_t i2 = src.face_vertex_indices[idxCursor + 2];
        if (i0 < 0 || i1 < 0 || i2 < 0 ||
            static_cast<size_t>(i0) >= src.points.size() ||
            static_cast<size_t>(i1) >= src.points.size() ||
            static_cast<size_t>(i2) >= src.points.size()) {
            idxCursor += static_cast<size_t>(count);
            continue;
        }
        const glm::vec3 p0 = toPoint(src.points[static_cast<size_t>(i0)]);
        const glm::vec3 p1 = toPoint(src.points[static_cast<size_t>(i1)]);
        const glm::vec3 p2 = toPoint(src.points[static_cast<size_t>(i2)]);
        glm::vec3 faceN = glm::cross(p1 - p0, p2 - p0);
        const float faceLen = glm::length(faceN);
        faceN = (faceLen > 1e-6f) ? (faceN / faceLen) : glm::vec3(0.0f, 1.0f, 0.0f);

        auto fetchCornerNormal = [&](size_t cornerOffset, int32_t ptIdx) -> glm::vec3 {
            if (src.normals.empty()) {
                return faceN;
            }
            switch (src.normal_interpolation) {
                case rt::usd::UsdNormalInterpolation::FaceVarying:
                    if (idxCursor + cornerOffset < src.normals.size()) {
                        return toNormal(src.normals[idxCursor + cornerOffset]);
                    }
                    break;
                case rt::usd::UsdNormalInterpolation::Uniform:
                    if (faceIdx < src.normals.size()) {
                        return toNormal(src.normals[faceIdx]);
                    }
                    break;
                case rt::usd::UsdNormalInterpolation::Constant:
                    return toNormal(src.normals[0]);
                case rt::usd::UsdNormalInterpolation::Vertex:
                default:
                    if (ptIdx >= 0 && static_cast<size_t>(ptIdx) < src.normals.size()) {
                        return toNormal(src.normals[static_cast<size_t>(ptIdx)]);
                    }
                    break;
            }
            return faceN;
        };

        // Fan triangulate: (0, k, k+1) emitting per-corner vertices so faceVarying normals stay exact
        const uint32_t baseVert = static_cast<uint32_t>(m.vertices.size());
        for (int32_t k = 0; k < count; ++k) {
            const int32_t ptIdx = src.face_vertex_indices[idxCursor + static_cast<size_t>(k)];
            const glm::vec3 pt = (ptIdx >= 0 && static_cast<size_t>(ptIdx) < src.points.size())
                ? toPoint(src.points[static_cast<size_t>(ptIdx)])
                : glm::vec3(0.0f);
            const glm::vec3 n = fetchCornerNormal(static_cast<size_t>(k), ptIdx);
            m.vertices.push_back(Vertex{ pt, n, {0.0f, 0.0f} });
        }
        for (int32_t k = 1; k + 1 < count; ++k) {
            m.indices.push_back(baseVert);
            m.indices.push_back(baseVert + static_cast<uint32_t>(k));
            m.indices.push_back(baseVert + static_cast<uint32_t>(k + 1));
        }

        idxCursor += static_cast<size_t>(count);
    }

    m.ComputeBounds();
    return m;
}

rt::usd::UsdPrimType InferPrimTypeFromSceneEntity(const Scene& scene, const Entity& ent) {
    if (ent.meshIndex < 0 || static_cast<size_t>(ent.meshIndex) >= scene.meshes.size()) {
        return rt::usd::UsdPrimType::Xform;
    }
    const Mesh& mesh = scene.meshes[static_cast<size_t>(ent.meshIndex)];
    if (mesh.sourceDesc.type == MeshSourceType::ProceduralBox ||
        mesh.name.find("Box") != std::string::npos ||
        mesh.name.find("Cube") != std::string::npos) {
        return rt::usd::UsdPrimType::Cube;
    }
    if (mesh.sourceDesc.type == MeshSourceType::ProceduralSphere ||
        mesh.name.find("Sphere") != std::string::npos) {
        return rt::usd::UsdPrimType::Sphere;
    }
    if (mesh.name.find("Cylinder") != std::string::npos) {
        return rt::usd::UsdPrimType::Cylinder;
    }
    return rt::usd::UsdPrimType::Mesh;
}

glm::quat AxisAlignRotationForCanonicalY(char authoredAxis, rt::usd::UpAxis stageAxis) {
    // Our procedural Cylinder/Capsule mesh is oriented along canonical +Y.
    // Determine which canonical axis the authored axis maps to:
    char canonicalAxis = authoredAxis;
    if (stageAxis == rt::usd::UpAxis::Z) {
        if (authoredAxis == 'Z') canonicalAxis = 'Y';
        else if (authoredAxis == 'Y') canonicalAxis = 'Z';
        else canonicalAxis = 'X';
    }
    if (canonicalAxis == 'X') {
        return glm::angleAxis(glm::radians(-90.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    }
    if (canonicalAxis == 'Z') {
        return glm::angleAxis(glm::radians(90.0f), glm::vec3(1.0f, 0.0f, 0.0f));
    }
    return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

glm::vec3 ComputePrimShapeScale(const rt::usd::UsdPrim& prim, const glm::vec3& canonicalScale) {
    switch (prim.type) {
        case rt::usd::UsdPrimType::Cube: {
            const float halfSide = prim.size * 0.5f;
            return canonicalScale * halfSide;
        }
        case rt::usd::UsdPrimType::Sphere:
            return canonicalScale * prim.radius;
        case rt::usd::UsdPrimType::Cylinder:
        case rt::usd::UsdPrimType::Capsule:
            return glm::vec3(
                canonicalScale.x * prim.radius,
                canonicalScale.y * (prim.height * 0.5f),
                canonicalScale.z * prim.radius);
        default:
            return canonicalScale;
    }
}

void FrameCameraOnSceneBounds(Scene& scene) {
    scene.UpdateTransforms();
    AABB bounds;
    bool hasAny = false;
    for (const auto& ent : scene.entities) {
        if (!ent.visible || ent.meshIndex < 0 || static_cast<size_t>(ent.meshIndex) >= scene.meshes.size()) {
            continue;
        }
        const Mesh& m = scene.meshes[static_cast<size_t>(ent.meshIndex)];
        if (!m.localBounds.IsValid()) {
            continue;
        }
        const glm::mat4& w = ent.transform.GetWorldMatrix();
        const glm::vec3 mn = m.localBounds.min;
        const glm::vec3 mx = m.localBounds.max;
        for (int ix = 0; ix < 2; ++ix) {
            for (int iy = 0; iy < 2; ++iy) {
                for (int iz = 0; iz < 2; ++iz) {
                    const glm::vec3 corner(ix ? mx.x : mn.x, iy ? mx.y : mn.y, iz ? mx.z : mn.z);
                    bounds.Expand(glm::vec3(w * glm::vec4(corner, 1.0f)));
                    hasAny = true;
                }
            }
        }
    }
    if (!hasAny || !bounds.IsValid()) {
        scene.camera.LookAt(glm::vec3(0.0f, 3.0f, 6.0f), glm::vec3(0.0f, 0.5f, 0.0f));
        return;
    }
    const glm::vec3 center = bounds.Center();
    const float radius = std::max(1.5f, glm::length(bounds.Extent()) * 0.5f);
    scene.camera.LookAt(center + glm::vec3(0.0f, radius * 0.65f, radius * 1.15f), center);
}

} // namespace

void StageManager::CaptureStageFromScene(const Scene& scene, const std::string& stageLabel) {
    m_Stage.Clear();
    m_Stage.up_axis = rt::usd::UpAxis::Y;
    m_Stage.meters_per_unit = 1.0f;
    m_Stage.default_prim = "World";
    m_StageLabel = stageLabel;
    m_ExternalUsdaActive = false;

    m_PrimToEntity.clear();
    m_PrimToGhostEntity.clear();
    m_MatPathToSceneIdx.clear();
    m_BridgeGhostMatIdx = -1;

    rt::usd::UsdPrim world;
    world.name = "World";
    world.path = "/World";
    world.type = rt::usd::UsdPrimType::Xform;
    m_Stage.AddPrim(std::move(world));

    // Export Scene materials into /World/Materials/* with spec-compliant PhysicsMaterialAPI
    std::vector<std::string> matPaths(scene.materials.size());
    std::unordered_set<std::string> usedMatNames;
    for (size_t i = 0; i < scene.materials.size(); ++i) {
        const Material& sm = scene.materials[i];
        std::string base = SanitizePrimName(sm.name, "Material_" + std::to_string(i));
        std::string unique = base;
        int suffix = 1;
        while (usedMatNames.count(unique)) {
            unique = base + "_" + std::to_string(suffix++);
        }
        usedMatNames.insert(unique);

        rt::usd::UsdMaterial um;
        um.name = unique;
        um.path = "/World/Materials/" + unique;
        um.diffuse_color = { sm.albedo.x, sm.albedo.y, sm.albedo.z };
        um.roughness = sm.roughness;
        um.metallic = sm.metallic;
        um.ior = sm.ior;
        um.opacity = std::clamp(1.0f - sm.transmission, 0.0f, 1.0f);
        um.emissive_color = { sm.emissionColor.x, sm.emissionColor.y, sm.emissionColor.z };
        um.emissive_intensity = sm.emissionStrength;
        um.physics_material.has_physics_material = true;
        um.physics_material.static_friction = 0.60f;
        um.physics_material.dynamic_friction = 0.50f;
        um.physics_material.restitution = 0.05f;

        matPaths[i] = um.path;
        m_MatPathToSceneIdx[um.path] = static_cast<int32_t>(i);
        m_Stage.AddMaterial(std::move(um));
    }

    // Export Scene entities hierarchically under /World/...
    std::vector<std::string> entityPaths(scene.entities.size());
    std::unordered_set<std::string> usedPaths;
    auto buildEntityPath = [&](auto&& self, uint32_t entIdx) -> std::string {
        if (!entityPaths[entIdx].empty()) {
            return entityPaths[entIdx];
        }
        const Entity& ent = scene.entities[entIdx];
        std::string parentPath = "/World";
        if (ent.parentIndex >= 0 && static_cast<size_t>(ent.parentIndex) < scene.entities.size()) {
            parentPath = self(self, static_cast<uint32_t>(ent.parentIndex));
        }
        std::string base = SanitizePrimName(ent.name, "Entity_" + std::to_string(entIdx));
        std::string candidate = parentPath + "/" + base;
        int suffix = 1;
        while (usedPaths.count(candidate)) {
            candidate = parentPath + "/" + base + "_" + std::to_string(suffix++);
        }
        usedPaths.insert(candidate);
        entityPaths[entIdx] = candidate;
        return candidate;
    };

    for (uint32_t i = 0; i < static_cast<uint32_t>(scene.entities.size()); ++i) {
        const Entity& ent = scene.entities[i];
        const std::string fullPath = buildEntityPath(buildEntityPath, i);
        const size_t slash = fullPath.find_last_of('/');
        const std::string parentPath = (slash != std::string::npos && slash > 0) ? fullPath.substr(0, slash) : "/World";
        const std::string primName = (slash != std::string::npos) ? fullPath.substr(slash + 1) : fullPath;

        rt::usd::UsdPrim prim;
        prim.path = fullPath;
        prim.name = primName;
        prim.parent_path = parentPath;
        prim.type = InferPrimTypeFromSceneEntity(scene, ent);
        prim.visible = ent.visible;

        const glm::vec3 p = ent.transform.GetPosition();
        const glm::quat q = ent.transform.GetRotation();
        const glm::vec3 s = ent.transform.GetScale();
        prim.translate = { p.x, p.y, p.z };
        prim.orient_xyzw = rt::usd::FrameTransform::CanonicalizeQuatXYZW({ q.x, q.y, q.z, q.w });
        prim.scale = { s.x, s.y, s.z };
        prim.size = 2.0f;
        prim.radius = 1.0f;
        prim.height = 2.0f;
        prim.axis = 'Y';

        if (ent.materialIndex >= 0 && static_cast<size_t>(ent.materialIndex) < matPaths.size()) {
            prim.material_binding = matPaths[static_cast<size_t>(ent.materialIndex)];
        }

        // Tag known World-Model dynamic bodies cleanly as UsdPhysics rigid bodies
        const bool isGhost = (ent.name.find("Ghost") != std::string::npos);
        const bool isDynamic = !isGhost && (ent.name.find("Rover") != std::string::npos ||
                                            ent.name.find("Block") != std::string::npos ||
                                            ent.name.find("Cart") != std::string::npos ||
                                            ent.name.find("Pole") != std::string::npos);
        if (!isGhost && ent.meshIndex >= 0) {
            prim.physics.has_collider = true;
            if (!prim.material_binding.empty()) {
                prim.physics.physics_material_binding = prim.material_binding;
            }
            if (isDynamic) {
                prim.physics.has_rigid_body = true;
                prim.physics.is_static = false;
                prim.physics.mass = (ent.name.find("Rover") != std::string::npos) ? 4.2f : 2.0f;
            }
        }

        if (prim.type == rt::usd::UsdPrimType::Mesh &&
            ent.meshIndex >= 0 && static_cast<size_t>(ent.meshIndex) < scene.meshes.size()) {
            const Mesh& mesh = scene.meshes[static_cast<size_t>(ent.meshIndex)];
            prim.mesh.points.reserve(mesh.vertices.size());
            prim.mesh.normals.reserve(mesh.vertices.size());
            prim.mesh.normal_interpolation = rt::usd::UsdNormalInterpolation::Vertex;
            for (const auto& v : mesh.vertices) {
                prim.mesh.points.push_back({ v.position.x, v.position.y, v.position.z });
                prim.mesh.normals.push_back({ v.normal.x, v.normal.y, v.normal.z });
            }
            const size_t triCount = mesh.indices.size() / 3;
            prim.mesh.face_vertex_counts.assign(triCount, 3);
            prim.mesh.face_vertex_indices.reserve(triCount * 3);
            for (size_t k = 0; k < triCount * 3; ++k) {
                prim.mesh.face_vertex_indices.push_back(static_cast<int32_t>(mesh.indices[k]));
            }
        }

        m_PrimToEntity[prim.path] = i;
        m_Stage.AddPrim(std::move(prim));
    }
}

void StageManager::SyncLiveTransformsFromScene(const Scene& scene) {
    if (m_ExternalUsdaActive) {
        return;
    }
    // If entity count changed (e.g. new bodies spawned by WorldModelBridge), refresh stage graph cleanly
    if (m_PrimToEntity.size() != scene.entities.size()) {
        CaptureStageFromScene(scene, m_StageLabel);
        return;
    }

    for (auto& prim : m_Stage.prims) {
        const auto it = m_PrimToEntity.find(prim.path);
        if (it == m_PrimToEntity.end() || it->second >= scene.entities.size()) {
            continue;
        }
        const Entity& ent = scene.entities[it->second];
        const glm::vec3 p = ent.transform.GetPosition();
        const glm::quat q = ent.transform.GetRotation();
        const glm::vec3 s = ent.transform.GetScale();
        prim.translate = { p.x, p.y, p.z };
        prim.orient_xyzw = rt::usd::FrameTransform::CanonicalizeQuatXYZW({ q.x, q.y, q.z, q.w });
        prim.scale = { s.x, s.y, s.z };
        prim.visible = ent.visible;
    }
}

bool StageManager::LoadStageFromUsda(Scene& scene, const std::filesystem::path& path, std::string* outError) {
    rt::usd::UsdStage loaded;
    const auto res = rt::usd::LoadUsdaFile(path, loaded);
    if (!res.success) {
        Logger::Error("StageManager", res.error);
        if (outError) *outError = res.error;
        return false;
    }

    for (const auto& warn : loaded.warnings) {
        Logger::Warn("StageManager", warn);
    }

    scene.Clear();
    scene.environment.type = EnvironmentType::ProceduralSky;
    scene.environment.skyZenithColor = glm::vec3(0.14f, 0.24f, 0.44f);
    scene.environment.skyHorizonColor = glm::vec3(0.68f, 0.76f, 0.86f);
    scene.environment.groundColor = glm::vec3(0.14f, 0.15f, 0.18f);
    scene.environment.intensity = 1.1f;

    m_PrimToEntity.clear();
    m_PrimToGhostEntity.clear();
    m_MatPathToSceneIdx.clear();
    m_BridgeGhostMatIdx = -1;

    // 1. Default material fallback + UsdPreviewSurface materials
    Material defaultMat;
    defaultMat.name = "DefaultUsdMaterial";
    defaultMat.albedo = glm::vec3(0.72f, 0.74f, 0.78f);
    defaultMat.roughness = 0.50f;
    const int32_t defaultMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(defaultMat)));

    for (const auto& um : loaded.materials) {
        Material m;
        m.name = um.name;
        m.albedo = glm::vec3(um.diffuse_color[0], um.diffuse_color[1], um.diffuse_color[2]);
        m.roughness = std::clamp(um.roughness, 0.02f, 1.0f);
        m.metallic = std::clamp(um.metallic, 0.0f, 1.0f);
        m.ior = std::clamp(um.ior, 1.0f, 3.0f);
        m.transmission = std::clamp(1.0f - um.opacity, 0.0f, 1.0f);
        m.emissionColor = glm::vec3(um.emissive_color[0], um.emissive_color[1], um.emissive_color[2]);
        m.emissionStrength = std::max(0.0f, um.emissive_intensity);
        const int32_t idx = static_cast<int32_t>(scene.AddMaterial(std::move(m)));
        m_MatPathToSceneIdx[um.path] = idx;
    }

    // 2. Shared procedural primitive meshes
    const int32_t cubeMeshIdx = static_cast<int32_t>(scene.AddMesh(MakeUnitBoxMesh("USD_UnitCube")));
    const int32_t sphereMeshIdx = static_cast<int32_t>(scene.AddMesh(Mesh::CreateUVSphere(1.0f, 24u, 36u, "USD_UnitSphere")));
    const int32_t cylMeshIdx = static_cast<int32_t>(scene.AddMesh(MakeUnitCylinderMesh(28u, "USD_UnitCylinder")));

    // 3. Instantiate entities for every UsdPrim (skipping Material/Shader/Scope/PhysicsScene)
    for (const auto& prim : loaded.prims) {
        if (prim.type == rt::usd::UsdPrimType::Material ||
            prim.type == rt::usd::UsdPrimType::Shader ||
            prim.type == rt::usd::UsdPrimType::Scope ||
            prim.type == rt::usd::UsdPrimType::PhysicsScene) {
            continue;
        }

        int32_t meshIdx = Entity::kInvalidIndex;
        if (prim.type == rt::usd::UsdPrimType::Cube) {
            meshIdx = cubeMeshIdx;
        } else if (prim.type == rt::usd::UsdPrimType::Sphere) {
            meshIdx = sphereMeshIdx;
        } else if (prim.type == rt::usd::UsdPrimType::Cylinder || prim.type == rt::usd::UsdPrimType::Capsule) {
            meshIdx = cylMeshIdx;
        } else if (prim.type == rt::usd::UsdPrimType::Mesh) {
            Mesh customMesh = MakeUsdMeshTriangulated(prim, loaded.up_axis, loaded.meters_per_unit);
            if (!customMesh.vertices.empty()) {
                meshIdx = static_cast<int32_t>(scene.AddMesh(std::move(customMesh)));
            }
        }

        int32_t matIdx = (meshIdx != Entity::kInvalidIndex) ? defaultMatIdx : Entity::kInvalidIndex;
        if (!prim.material_binding.empty()) {
            const auto it = m_MatPathToSceneIdx.find(prim.material_binding);
            if (it != m_MatPathToSceneIdx.end()) {
                matIdx = it->second;
            }
        }

        const uint32_t entIdx = scene.CreateEntity(prim.name, meshIdx, matIdx);
        Entity& ent = scene.entities[entIdx];
        ent.visible = prim.visible;

        // Guardrail 2: canonical FrameTransform (pos basis rotation, positive scale permutation, quat conjugation)
        const auto posC = rt::usd::FrameTransform::ToCanonicalPos(prim.translate, loaded.up_axis, loaded.meters_per_unit);
        const auto quatC = rt::usd::FrameTransform::ToCanonicalQuat(prim.orient_xyzw, loaded.up_axis);
        const auto scaleC = rt::usd::FrameTransform::ToCanonicalScale(prim.scale, loaded.up_axis, 1.0f);

        glm::quat finalRot(quatC[3], quatC[0], quatC[1], quatC[2]);
        if (prim.type == rt::usd::UsdPrimType::Cylinder || prim.type == rt::usd::UsdPrimType::Capsule) {
            finalRot = glm::normalize(finalRot * AxisAlignRotationForCanonicalY(prim.axis, loaded.up_axis));
        }

        const glm::vec3 shapeScale = ComputePrimShapeScale(
            prim,
            glm::vec3(scaleC[0], scaleC[1], scaleC[2]) * loaded.meters_per_unit);

        ent.transform.SetPosition(glm::vec3(posC[0], posC[1], posC[2]));
        ent.transform.SetRotation(finalRot);
        ent.transform.SetScale(shapeScale);

        if (!prim.parent_path.empty()) {
            const auto pit = m_PrimToEntity.find(prim.parent_path);
            if (pit != m_PrimToEntity.end()) {
                scene.SetEntityParent(entIdx, static_cast<int32_t>(pit->second));
            }
        }

        m_PrimToEntity[prim.path] = entIdx;
    }

    m_Stage = std::move(loaded);
    m_StageLabel = path.filename().string();
    m_ExternalUsdaActive = true;

    FrameCameraOnSceneBounds(scene);
    scene.MarkGeometryDirty();
    scene.MarkMaterialsDirty();
    scene.MarkEnvironmentDirty();

    Logger::Info("StageManager", "Loaded OpenUSD stage '" + path.string() + "' (" +
        std::to_string(m_Stage.prims.size()) + " prims, " +
        std::to_string(m_Stage.materials.size()) + " materials, upAxis=" +
        (m_Stage.up_axis == rt::usd::UpAxis::Z ? "Z" : "Y") + ")");
    return true;
}

bool StageManager::SaveStageToUsda(const Scene& scene, const std::filesystem::path& path, std::string* outError) {
    // Sync any MaterialEditorPanel edits back into m_Stage.materials before exporting
    for (auto& um : m_Stage.materials) {
        const auto it = m_MatPathToSceneIdx.find(um.path);
        if (it == m_MatPathToSceneIdx.end() ||
            it->second < 0 || static_cast<size_t>(it->second) >= scene.materials.size()) {
            continue;
        }
        const Material& sm = scene.materials[static_cast<size_t>(it->second)];
        um.diffuse_color = { sm.albedo.x, sm.albedo.y, sm.albedo.z };
        um.roughness = sm.roughness;
        um.metallic = sm.metallic;
        um.ior = sm.ior;
        um.opacity = std::clamp(1.0f - sm.transmission, 0.0f, 1.0f);
        um.emissive_color = { sm.emissionColor.x, sm.emissionColor.y, sm.emissionColor.z };
        um.emissive_intensity = sm.emissionStrength;
    }

    if (!m_ExternalUsdaActive) {
        SyncLiveTransformsFromScene(scene);
    }

    const auto res = rt::usd::SaveUsdaFile(m_Stage, path);
    if (!res.success) {
        Logger::Error("StageManager", res.error);
        if (outError) *outError = res.error;
        return false;
    }
    m_Stage.source_path = path.string();
    m_StageLabel = path.filename().string();
    Logger::Info("StageManager", "Exported OpenUSD stage -> " + path.string());
    return true;
}

void StageManager::NewEmptyStage(Scene& scene) {
    scene.Clear();
    m_Stage.Clear();
    m_Stage.up_axis = rt::usd::UpAxis::Y;
    m_Stage.meters_per_unit = 1.0f;
    m_Stage.default_prim = "World";
    m_StageLabel = "Untitled.usda";
    m_ExternalUsdaActive = true;

    m_PrimToEntity.clear();
    m_PrimToGhostEntity.clear();
    m_MatPathToSceneIdx.clear();
    m_BridgeGhostMatIdx = -1;

    rt::usd::UsdPrim world;
    world.name = "World";
    world.path = "/World";
    world.type = rt::usd::UsdPrimType::Xform;
    m_Stage.AddPrim(std::move(world));

    const uint32_t rootEnt = scene.CreateEntity("World", Entity::kInvalidIndex, Entity::kInvalidIndex);
    m_PrimToEntity["/World"] = rootEnt;

    scene.camera.LookAt(glm::vec3(0.0f, 3.0f, 6.0f), glm::vec3(0.0f, 0.5f, 0.0f));
    scene.MarkGeometryDirty();
    scene.MarkMaterialsDirty();
    scene.MarkEnvironmentDirty();
}

void StageManager::SetPrimVisible(Scene& scene, uint32_t primIdx, bool visible) {
    if (primIdx >= m_Stage.prims.size()) {
        return;
    }
    auto& prim = m_Stage.prims[primIdx];
    prim.visible = visible;
    const auto it = m_PrimToEntity.find(prim.path);
    if (it != m_PrimToEntity.end() && it->second < scene.entities.size()) {
        scene.entities[it->second].visible = visible;
        scene.MarkGeometryDirty();
    }
}

bool StageManager::GetPrimLocalTransformCanonical(
    const Scene& scene,
    uint32_t primIdx,
    glm::vec3& outPosY,
    glm::vec3& outEulerDegY,
    glm::vec3& outScaleY) const
{
    if (primIdx >= m_Stage.prims.size()) {
        return false;
    }
    const auto& prim = m_Stage.prims[primIdx];
    const auto it = m_PrimToEntity.find(prim.path);
    if (it != m_PrimToEntity.end() && it->second < scene.entities.size()) {
        const Entity& ent = scene.entities[it->second];
        outPosY = ent.transform.GetPosition();
        outEulerDegY = ent.transform.GetEulerDegrees();
        outScaleY = ent.transform.GetScale();
        return true;
    }
    const auto p = rt::usd::FrameTransform::ToCanonicalPos(prim.translate, m_Stage.up_axis, m_Stage.meters_per_unit);
    const auto q = rt::usd::FrameTransform::ToCanonicalQuat(prim.orient_xyzw, m_Stage.up_axis);
    const auto s = rt::usd::FrameTransform::ToCanonicalScale(prim.scale, m_Stage.up_axis, m_Stage.meters_per_unit);
    const auto e = rt::usd::FrameTransform::QuatXYZWToEulerXYZDegrees(q);
    outPosY = glm::vec3(p[0], p[1], p[2]);
    outEulerDegY = glm::vec3(e[0], e[1], e[2]);
    outScaleY = glm::vec3(s[0], s[1], s[2]);
    return true;
}

void StageManager::SetPrimLocalTransformCanonical(
    Scene& scene,
    uint32_t primIdx,
    const glm::vec3& posY,
    const glm::vec3& eulerDegY,
    const glm::vec3& scaleY)
{
    if (primIdx >= m_Stage.prims.size()) {
        return;
    }
    auto& prim = m_Stage.prims[primIdx];
    const glm::vec3 safeScale(
        std::max(0.001f, scaleY.x),
        std::max(0.001f, scaleY.y),
        std::max(0.001f, scaleY.z));
    const glm::quat qY = glm::normalize(glm::quat(glm::radians(eulerDegY)));

    const auto it = m_PrimToEntity.find(prim.path);
    if (it != m_PrimToEntity.end() && it->second < scene.entities.size()) {
        Entity& ent = scene.entities[it->second];
        ent.transform.SetPosition(posY);
        ent.transform.SetRotation(qY);
        ent.transform.SetScale(safeScale);
        scene.MarkGeometryDirty();
    }

    // Write back into UsdPrim in the stage's authored coordinate convention
    const std::array<float, 3> pY{ posY.x, posY.y, posY.z };
    const std::array<float, 4> qYArr = rt::usd::FrameTransform::CanonicalizeQuatXYZW({ qY.x, qY.y, qY.z, qY.w });
    const std::array<float, 3> sY{ safeScale.x, safeScale.y, safeScale.z };

    if (m_Stage.up_axis == rt::usd::UpAxis::Z) {
        prim.translate = rt::usd::FrameTransform::PosYToZ(pY, m_Stage.meters_per_unit);
        prim.orient_xyzw = rt::usd::FrameTransform::QuatYToZ(qYArr);
        prim.scale = rt::usd::FrameTransform::ScaleYToZ(sY, m_Stage.meters_per_unit);
    } else {
        const float inv = (m_Stage.meters_per_unit > 0.0f) ? (1.0f / m_Stage.meters_per_unit) : 1.0f;
        prim.translate = { pY[0] * inv, pY[1] * inv, pY[2] * inv };
        prim.orient_xyzw = qYArr;
        prim.scale = { sY[0] * inv, sY[1] * inv, sY[2] * inv };
    }
}

int32_t StageManager::FindSceneMaterialIndexForPrim(uint32_t primIdx) const {
    if (primIdx >= m_Stage.prims.size()) {
        return -1;
    }
    const auto& prim = m_Stage.prims[primIdx];
    const auto it = m_MatPathToSceneIdx.find(prim.material_binding);
    return (it != m_MatPathToSceneIdx.end()) ? it->second : -1;
}

int32_t StageManager::FindSceneEntityIndexForPrim(uint32_t primIdx) const {
    if (primIdx >= m_Stage.prims.size()) {
        return -1;
    }
    const auto it = m_PrimToEntity.find(m_Stage.prims[primIdx].path);
    return (it != m_PrimToEntity.end()) ? static_cast<int32_t>(it->second) : -1;
}

bool StageManager::StartStateBridge(const std::string& bindHost, uint16_t port, std::string* outError) {
    std::string err;
    if (!m_BridgeServer.Start(bindHost, port, &err)) {
        m_BridgeStatus.running = false;
        m_BridgeStatus.lastError = err;
        Logger::Error("StageManager", "State Bridge start failed: " + err);
        if (outError) *outError = err;
        return false;
    }
    m_BridgeStatus.running = true;
    m_BridgeStatus.activeStream = false;
    m_BridgeStatus.bindHost = m_BridgeServer.GetBindHost();
    m_BridgeStatus.port = m_BridgeServer.GetPort();
    m_BridgeStatus.packetsReceived = 0;
    m_BridgeStatus.lastError.clear();
    Logger::Info("StageManager", "Python State Bridge listening on UDP " +
        m_BridgeStatus.bindHost + ":" + std::to_string(m_BridgeStatus.port));
    return true;
}

void StageManager::StopStateBridge() {
    m_BridgeServer.Stop();
    m_BridgeStatus.running = false;
    m_BridgeStatus.activeStream = false;
}

void StageManager::UpdateBridgeGhostTint(Scene& scene, float epistemicStd) {
    if (m_BridgeGhostMatIdx < 0 || static_cast<size_t>(m_BridgeGhostMatIdx) >= scene.materials.size()) {
        return;
    }
    const float t = std::clamp((epistemicStd - 0.04f) / 0.30f, 0.0f, 1.0f);
    glm::vec3 tint;
    if (t < 0.5f) {
        const float u = t * 2.0f;
        tint = glm::mix(glm::vec3(0.18f, 0.85f, 0.98f), glm::vec3(0.96f, 0.72f, 0.16f), u);
    } else {
        const float u = (t - 0.5f) * 2.0f;
        tint = glm::mix(glm::vec3(0.96f, 0.72f, 0.16f), glm::vec3(0.96f, 0.35f, 0.72f), u);
    }
    Material& gm = scene.materials[static_cast<size_t>(m_BridgeGhostMatIdx)];
    gm.albedo = tint;
    gm.emissionColor = tint;
    gm.emissionStrength = 0.65f + 0.85f * t;
    scene.MarkMaterialsDirty();
}

bool StageManager::PollStateBridge(Scene& scene, double nowSec) {
    if (!m_BridgeServer.IsRunning()) {
        m_BridgeStatus.activeStream = false;
        return false;
    }

    rt::usd::StateBridgeFrame frame;
    if (!m_BridgeServer.PollLatest(frame)) {
        m_BridgeStatus.activeStream = (nowSec - m_LastBridgePacketWallSec) <= 1.5;
        return false;
    }

    m_LastBridgePacketWallSec = nowSec;
    m_BridgeStatus.activeStream = true;
    m_BridgeStatus.packetsReceived = m_BridgeServer.GetPacketsReceived();
    m_BridgeStatus.lastStepIndex = frame.step_index;
    m_BridgeStatus.lastSimTimeSec = frame.sim_time_sec;
    m_BridgeStatus.lastSourceName = frame.source_name;

    bool mutated = false;
    for (const auto& bp : frame.prims) {
        const auto it = m_PrimToEntity.find(bp.prim_path);
        if (it == m_PrimToEntity.end() || it->second >= scene.entities.size()) {
            continue;
        }
        Entity& ent = scene.entities[it->second];
        ent.visible = bp.visible;
        ent.transform.SetPosition(glm::vec3(bp.pos[0], bp.pos[1], bp.pos[2]));
        ent.transform.SetRotation(glm::quat(bp.quat[3], bp.quat[0], bp.quat[1], bp.quat[2]));

        if (rt::usd::UsdPrim* prim = m_Stage.FindPrim(bp.prim_path)) {
            const glm::vec3 shapeScale = ComputePrimShapeScale(
                *prim, glm::vec3(bp.scale[0], bp.scale[1], bp.scale[2]));
            ent.transform.SetScale(shapeScale);
            if (m_Stage.up_axis == rt::usd::UpAxis::Z) {
                prim->translate = rt::usd::FrameTransform::PosYToZ(bp.pos, m_Stage.meters_per_unit);
                prim->orient_xyzw = rt::usd::FrameTransform::QuatYToZ(bp.quat);
                prim->scale = rt::usd::FrameTransform::ScaleYToZ(bp.scale, m_Stage.meters_per_unit);
            } else {
                prim->translate = bp.pos;
                prim->orient_xyzw = bp.quat;
                prim->scale = bp.scale;
            }
            prim->visible = bp.visible;
        } else {
            ent.transform.SetScale(glm::vec3(bp.scale[0], bp.scale[1], bp.scale[2]));
        }
        mutated = true;
    }

    if (!frame.ghosts.empty()) {
        if (m_BridgeGhostMatIdx < 0 || static_cast<size_t>(m_BridgeGhostMatIdx) >= scene.materials.size()) {
            Material gm;
            gm.name = "BridgeGhostMaterial";
            gm.albedo = glm::vec3(0.22f, 0.85f, 0.98f);
            gm.roughness = 0.25f;
            gm.transmission = 0.55f;
            gm.emissionColor = glm::vec3(0.22f, 0.85f, 0.98f);
            gm.emissionStrength = 0.9f;
            m_BridgeGhostMatIdx = static_cast<int32_t>(scene.AddMaterial(std::move(gm)));
            scene.MarkMaterialsDirty();
        }

        float maxEpistemic = 0.0f;
        for (const auto& bg : frame.ghosts) {
            maxEpistemic = std::max(maxEpistemic, bg.epistemic_std);
            const auto targetIt = m_PrimToEntity.find(bg.prim_path);
            if (targetIt == m_PrimToEntity.end() || targetIt->second >= scene.entities.size()) {
                continue;
            }
            const Entity& targetEnt = scene.entities[targetIt->second];
            if (targetEnt.meshIndex < 0) {
                continue;
            }

            uint32_t ghostEntIdx = 0;
            const auto git = m_PrimToGhostEntity.find(bg.prim_path);
            if (git == m_PrimToGhostEntity.end() || git->second >= scene.entities.size()) {
                ghostEntIdx = scene.CreateEntity(targetEnt.name + "_BridgeGhost", targetEnt.meshIndex, m_BridgeGhostMatIdx);
                m_PrimToGhostEntity[bg.prim_path] = ghostEntIdx;
            } else {
                ghostEntIdx = git->second;
            }

            Entity& ghostEnt = scene.entities[ghostEntIdx];
            ghostEnt.visible = true;
            ghostEnt.transform.SetPosition(glm::vec3(bg.pred_pos[0], bg.pred_pos[1], bg.pred_pos[2]));
            ghostEnt.transform.SetRotation(glm::quat(bg.pred_quat[3], bg.pred_quat[0], bg.pred_quat[1], bg.pred_quat[2]));
            ghostEnt.transform.SetScale(targetEnt.transform.GetScale() * 1.02f);
            mutated = true;
        }
        UpdateBridgeGhostTint(scene, maxEpistemic);
    }

    if (mutated) {
        scene.MarkGeometryDirty();
    }
    return mutated;
}

} // namespace RealityTransformer
