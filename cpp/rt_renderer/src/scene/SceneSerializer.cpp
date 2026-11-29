#include "scene/SceneSerializer.h"

#include "core/Logger.h"
#include "scene/ModelLoader.h"
#include "scene/Scene.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace RealityTransformer {

namespace {

bool IsFiniteVec3(const glm::vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool IsFiniteVec2(const glm::vec2& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

bool IsFiniteQuat(const glm::quat& q) noexcept {
    return std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z);
}

nlohmann::json Vec3ToJson(const glm::vec3& v) {
    return nlohmann::json::array({ v.x, v.y, v.z });
}

nlohmann::json Vec2ToJson(const glm::vec2& v) {
    return nlohmann::json::array({ v.x, v.y });
}

nlohmann::json QuatToJson(const glm::quat& q) {
    return nlohmann::json::array({ q.w, q.x, q.y, q.z });
}

bool ReadJsonVec3(const nlohmann::json& j, glm::vec3& out) {
    if (!j.is_array() || j.size() != 3) {
        return false;
    }
    for (size_t i = 0; i < 3; ++i) {
        if (!j[i].is_number()) {
            return false;
        }
    }
    out = glm::vec3(j[0].get<float>(), j[1].get<float>(), j[2].get<float>());
    return IsFiniteVec3(out);
}

bool ReadJsonVec2(const nlohmann::json& j, glm::vec2& out) {
    if (!j.is_array() || j.size() != 2) {
        return false;
    }
    if (!j[0].is_number() || !j[1].is_number()) {
        return false;
    }
    out = glm::vec2(j[0].get<float>(), j[1].get<float>());
    return IsFiniteVec2(out);
}

bool ReadJsonQuat(const nlohmann::json& j, glm::quat& out) {
    if (!j.is_array() || j.size() != 4) {
        return false;
    }
    for (size_t i = 0; i < 4; ++i) {
        if (!j[i].is_number()) {
            return false;
        }
    }
    out = glm::quat(j[0].get<float>(), j[1].get<float>(), j[2].get<float>(), j[3].get<float>());
    return IsFiniteQuat(out) && glm::dot(out, out) > 1e-12f;
}

std::string MakePortableRelativePath(
    const std::string& rawPath,
    const std::filesystem::path& baseDir)
{
    if (rawPath.empty()) {
        return {};
    }
    if (rawPath.rfind("embedded://", 0) == 0) {
        return rawPath;
    }

    std::filesystem::path p(rawPath);
    if (!baseDir.empty()) {
        std::error_code ec;
        const std::filesystem::path rel = std::filesystem::relative(p, baseDir, ec);
        if (!ec && !rel.empty()) {
            p = rel;
        }
    }
    std::string str = p.lexically_normal().generic_string();
    return str;
}

nlohmann::json SerializeSceneToJson(const Scene& scene, const std::filesystem::path& baseDir) {
    nlohmann::json root;
    root["schemaVersion"] = 1;
    root["engine"] = "RealityTransformer";

    root["camera"] = {
        { "position", Vec3ToJson(scene.camera.GetPosition()) },
        { "yaw", scene.camera.GetYawDegrees() },
        { "pitch", scene.camera.GetPitchDegrees() },
        { "fov", scene.camera.GetFovDegrees() },
        { "near", scene.camera.GetNearPlane() },
        { "far", scene.camera.GetFarPlane() },
        { "moveSpeed", scene.camera.GetMoveSpeed() },
        { "boostMultiplier", scene.camera.GetBoostMultiplier() },
        { "sensitivity", scene.camera.GetMouseSensitivity() },
        { "viewportWidth", scene.camera.GetViewportWidth() },
        { "viewportHeight", scene.camera.GetViewportHeight() }
    };

    const char* envTypeStr = (scene.environment.type == EnvironmentType::SolidColor)
        ? "SolidColor"
        : "ProceduralSky";
    root["environment"] = {
        { "type", envTypeStr },
        { "skyZenithColor", Vec3ToJson(scene.environment.skyZenithColor) },
        { "skyHorizonColor", Vec3ToJson(scene.environment.skyHorizonColor) },
        { "groundColor", Vec3ToJson(scene.environment.groundColor) },
        { "intensity", scene.environment.intensity }
    };

    nlohmann::json matsJson = nlohmann::json::array();
    for (const auto& mat : scene.materials) {
        matsJson.push_back({
            { "name", mat.name },
            { "albedo", Vec3ToJson(mat.albedo) },
            { "roughness", mat.roughness },
            { "metallic", mat.metallic },
            { "ior", mat.ior },
            { "transmission", mat.transmission },
            { "emissionColor", Vec3ToJson(mat.emissionColor) },
            { "emissionStrength", mat.emissionStrength },
            { "absorptionDensity", mat.absorptionDensity },
            { "flags", mat.flags },
            { "albedoTexture", MakePortableRelativePath(mat.albedoTexturePath, baseDir) },
            { "normalTexture", MakePortableRelativePath(mat.normalTexturePath, baseDir) },
            { "metallicRoughnessTexture", MakePortableRelativePath(mat.metallicRoughnessTexturePath, baseDir) },
            { "emissiveTexture", MakePortableRelativePath(mat.emissiveTexturePath, baseDir) }
        });
    }
    root["materials"] = std::move(matsJson);

    nlohmann::json meshesJson = nlohmann::json::array();
    for (const auto& mesh : scene.meshes) {
        nlohmann::json mj;
        mj["name"] = mesh.name;
        mj["defaultMaterialIndex"] = mesh.defaultMaterialIndex;

        if (mesh.sourceDesc.type == MeshSourceType::ModelFile && !mesh.sourceDesc.sourcePath.empty()) {
            mj["sourceType"] = "ModelFile";
            mj["sourcePath"] = MakePortableRelativePath(mesh.sourceDesc.sourcePath, baseDir);
            mj["submeshIndex"] = mesh.sourceDesc.submeshIndex;
        } else if (mesh.sourceDesc.type == MeshSourceType::ProceduralSphere) {
            mj["sourceType"] = "ProceduralSphere";
            mj["radius"] = mesh.sourceDesc.paramA.x;
            mj["stacks"] = static_cast<uint32_t>(std::max(4.0f, std::round(mesh.sourceDesc.paramA.y)));
            mj["slices"] = static_cast<uint32_t>(std::max(6.0f, std::round(mesh.sourceDesc.paramA.z)));
        } else {
            mj["sourceType"] = "Inline";
            nlohmann::json posArr = nlohmann::json::array();
            nlohmann::json normArr = nlohmann::json::array();
            nlohmann::json uvArr = nlohmann::json::array();
            for (const auto& v : mesh.vertices) {
                posArr.push_back(Vec3ToJson(v.position));
                normArr.push_back(Vec3ToJson(v.normal));
                uvArr.push_back(Vec2ToJson(v.texUV));
            }
            mj["positions"] = std::move(posArr);
            mj["normals"] = std::move(normArr);
            mj["texUVs"] = std::move(uvArr);
            mj["indices"] = mesh.indices;
        }
        meshesJson.push_back(std::move(mj));
    }
    root["meshes"] = std::move(meshesJson);

    nlohmann::json entitiesJson = nlohmann::json::array();
    for (const auto& ent : scene.entities) {
        entitiesJson.push_back({
            { "name", ent.name },
            { "parent", ent.parentIndex },
            { "visible", ent.visible },
            { "meshIndex", ent.meshIndex },
            { "materialIndex", ent.materialIndex },
            { "transform", {
                { "position", Vec3ToJson(ent.transform.GetPosition()) },
                { "rotationQuat", QuatToJson(ent.transform.GetRotation()) },
                { "rotationEulerDeg", Vec3ToJson(ent.transform.GetEulerDegrees()) },
                { "scale", Vec3ToJson(ent.transform.GetScale()) }
            }}
        });
    }
    root["entities"] = std::move(entitiesJson);

    return root;
}

bool ValidateNoHierarchyCycles(const std::vector<int32_t>& parents, std::string& outError) {
    // 0 = unvisited, 1 = visiting, 2 = visited
    std::vector<uint8_t> state(parents.size(), 0u);
    for (size_t i = 0; i < parents.size(); ++i) {
        if (state[i] != 0u) {
            continue;
        }
        size_t cur = i;
        std::vector<size_t> chain;
        while (true) {
            state[cur] = 1u;
            chain.push_back(cur);
            const int32_t p = parents[cur];
            if (p == Entity::kInvalidIndex) {
                break;
            }
            if (p < 0 || static_cast<size_t>(p) >= parents.size()) {
                outError = "Entity parent index out of range";
                return false;
            }
            const size_t pIdx = static_cast<size_t>(p);
            if (state[pIdx] == 1u) {
                outError = "Cyclic entity parent hierarchy detected";
                return false;
            }
            if (state[pIdx] == 2u) {
                break;
            }
            cur = pIdx;
        }
        for (const size_t idx : chain) {
            state[idx] = 2u;
        }
    }
    return true;
}

} // namespace

SerializeResult SceneSerializer::SaveToFile(const Scene& scene, const std::filesystem::path& path) {
    SerializeResult result;
    try {
        if (path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(path.parent_path(), ec);
        }

        const std::string content = SerializeToString(scene, path.parent_path());
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            result.error = "Failed to open scene file for writing: '" + path.string() + "'";
            Logger::Error("SceneSerializer", result.error);
            return result;
        }
        out << content;
        out.flush();
        if (!out.good()) {
            result.error = "Failed while writing scene file: '" + path.string() + "'";
            Logger::Error("SceneSerializer", result.error);
            return result;
        }

        result.success = true;
        return result;
    } catch (const std::exception& e) {
        result.error = std::string("Exception saving scene: ") + e.what();
        Logger::Error("SceneSerializer", result.error);
        return result;
    }
}

SerializeResult SceneSerializer::LoadFromFile(Scene& scene, const std::filesystem::path& path) {
    SerializeResult result;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || !std::filesystem::is_regular_file(path, ec)) {
        result.error = "Scene file not found: '" + path.string() + "'";
        Logger::Error("SceneSerializer", result.error);
        return result;
    }

    std::ifstream in(path);
    if (!in) {
        result.error = "Failed to open scene file: '" + path.string() + "'";
        Logger::Error("SceneSerializer", result.error);
        return result;
    }

    std::ostringstream oss;
    oss << in.rdbuf();
    return DeserializeFromString(scene, oss.str(), path.parent_path());
}

std::string SceneSerializer::SerializeToString(const Scene& scene, const std::filesystem::path& baseDir) {
    return SerializeSceneToJson(scene, baseDir).dump(2);
}

SerializeResult SceneSerializer::DeserializeFromString(
    Scene& scene,
    std::string_view jsonText,
    const std::filesystem::path& baseDir)
{
    SerializeResult result;
    Scene loaded;

    try {
        const nlohmann::json root = nlohmann::json::parse(jsonText);
        if (!root.is_object()) {
            result.error = "Scene JSON root must be an object";
            Logger::Error("SceneSerializer", result.error);
            return result;
        }

        if (!root.contains("schemaVersion") || !root["schemaVersion"].is_number_integer()) {
            result.error = "Unsupported or missing schemaVersion (expected integer 1)";
            Logger::Error("SceneSerializer", result.error);
            return result;
        }
        const int schemaVersion = root["schemaVersion"].get<int>();
        if (schemaVersion != 1) {
            result.error = "Unsupported or missing schemaVersion (expected 1)";
            Logger::Error("SceneSerializer", result.error);
            return result;
        }

        // 1. Camera
        if (root.contains("camera")) {
            const auto& cam = root["camera"];
            if (!cam.is_object()) {
                result.error = "Invalid camera object";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }
            if (cam.contains("position")) {
                glm::vec3 pos{};
                if (!ReadJsonVec3(cam["position"], pos)) {
                    result.error = "Invalid camera.position";
                    Logger::Error("SceneSerializer", result.error);
                    return result;
                }
                loaded.camera.SetPosition(pos);
            }
            const float yaw = cam.value("yaw", loaded.camera.GetYawDegrees());
            const float pitch = cam.value("pitch", loaded.camera.GetPitchDegrees());
            if (!std::isfinite(yaw) || !std::isfinite(pitch)) {
                result.error = "Non-finite camera yaw/pitch";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }
            loaded.camera.SetYawPitch(yaw, pitch);

            const float fov = cam.value("fov", loaded.camera.GetFovDegrees());
            const float nearP = cam.value("near", loaded.camera.GetNearPlane());
            const float farP = cam.value("far", loaded.camera.GetFarPlane());
            if (!std::isfinite(fov) || fov <= 1.0f || fov >= 179.0f ||
                !std::isfinite(nearP) || !std::isfinite(farP) || nearP <= 0.0f || nearP >= farP) {
                result.error = "Invalid camera fov/near/far bounds";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }
            loaded.camera.SetFovDegrees(fov);
            loaded.camera.SetNearFar(nearP, farP);

            const float moveSpeed = cam.value("moveSpeed", loaded.camera.GetMoveSpeed());
            const float boost = cam.value("boostMultiplier", loaded.camera.GetBoostMultiplier());
            const float sens = cam.value("sensitivity", loaded.camera.GetMouseSensitivity());
            if (!std::isfinite(moveSpeed) || !std::isfinite(boost) || !std::isfinite(sens)) {
                result.error = "Non-finite camera speed/sensitivity";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }
            loaded.camera.SetMoveSpeed(moveSpeed);
            loaded.camera.SetBoostMultiplier(boost);
            loaded.camera.SetMouseSensitivity(sens);

            const uint32_t vpW = cam.value("viewportWidth", loaded.camera.GetViewportWidth());
            const uint32_t vpH = cam.value("viewportHeight", loaded.camera.GetViewportHeight());
            if (vpW > 0 && vpH > 0) {
                loaded.camera.SetViewportSize(vpW, vpH);
            }
        }

        // 2. Environment
        if (root.contains("environment")) {
            const auto& env = root["environment"];
            if (!env.is_object()) {
                result.error = "Invalid environment object";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }
            const std::string envType = env.value("type", "ProceduralSky");
            if (envType == "ProceduralSky" || envType == "SkyGradient") {
                loaded.environment.type = EnvironmentType::ProceduralSky;
            } else if (envType == "SolidColor") {
                loaded.environment.type = EnvironmentType::SolidColor;
            } else {
                result.error = "Unknown environment.type: '" + envType + "'";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }
            if (env.contains("skyZenithColor") && !ReadJsonVec3(env["skyZenithColor"], loaded.environment.skyZenithColor)) {
                result.error = "Invalid environment.skyZenithColor";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }
            if (env.contains("skyHorizonColor") && !ReadJsonVec3(env["skyHorizonColor"], loaded.environment.skyHorizonColor)) {
                result.error = "Invalid environment.skyHorizonColor";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }
            if (env.contains("groundColor") && !ReadJsonVec3(env["groundColor"], loaded.environment.groundColor)) {
                result.error = "Invalid environment.groundColor";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }
            const float intensity = env.value("intensity", 1.0f);
            if (!std::isfinite(intensity) || intensity < 0.0f) {
                result.error = "Invalid environment.intensity";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }
            loaded.environment.intensity = intensity;
        }

        // 3. Materials
        if (root.contains("materials")) {
            if (!root["materials"].is_array()) {
                result.error = "Invalid materials array";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }
            for (const auto& mj : root["materials"]) {
                Material mat;
                mat.name = mj.value("name", "Material");
                if (mj.contains("albedo") && !ReadJsonVec3(mj["albedo"], mat.albedo)) {
                    result.error = "Invalid material.albedo";
                    Logger::Error("SceneSerializer", result.error);
                    return result;
                }
                if (mj.contains("emissionColor") && !ReadJsonVec3(mj["emissionColor"], mat.emissionColor)) {
                    result.error = "Invalid material.emissionColor";
                    Logger::Error("SceneSerializer", result.error);
                    return result;
                }
                mat.roughness = mj.value("roughness", mat.roughness);
                mat.metallic = mj.value("metallic", mat.metallic);
                mat.ior = mj.value("ior", mat.ior);
                mat.transmission = mj.value("transmission", mat.transmission);
                mat.emissionStrength = mj.value("emissionStrength", mat.emissionStrength);
                mat.absorptionDensity = mj.value("absorptionDensity", mat.absorptionDensity);
                mat.flags = mj.value("flags", mat.flags);

                if (!std::isfinite(mat.roughness) || !std::isfinite(mat.metallic) ||
                    !std::isfinite(mat.ior) || !std::isfinite(mat.transmission) ||
                    !std::isfinite(mat.emissionStrength) || !std::isfinite(mat.absorptionDensity)) {
                    result.error = "Non-finite scalar parameter in material '" + mat.name + "'";
                    Logger::Error("SceneSerializer", result.error);
                    return result;
                }

                auto resolveTexField = [&](const char* key) -> std::string {
                    const std::string raw = mj.value(key, std::string{});
                    if (raw.empty() || raw.rfind("embedded://", 0) == 0) {
                        return raw;
                    }
                    return ModelLoader::ResolvePortablePath(baseDir, raw).string();
                };

                mat.albedoTexturePath = resolveTexField("albedoTexture");
                mat.normalTexturePath = resolveTexField("normalTexture");
                mat.metallicRoughnessTexturePath = resolveTexField("metallicRoughnessTexture");
                mat.emissiveTexturePath = resolveTexField("emissiveTexture");
                loaded.AddMaterial(std::move(mat));
            }
        }

        // 4. Meshes (cache ModelFile loads per resolved path)
        std::unordered_map<std::string, Scene> modelCache;
        if (root.contains("meshes")) {
            if (!root["meshes"].is_array()) {
                result.error = "Invalid meshes array";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }
            for (const auto& mj : root["meshes"]) {
                const std::string srcType = mj.value("sourceType", "Inline");
                const std::string meshName = mj.value("name", "Mesh");
                const int32_t defMatIdx = mj.value("defaultMaterialIndex", -1);

                if (srcType == "ModelFile") {
                    const std::string rawPath = mj.value("sourcePath", std::string{});
                    const uint32_t submeshIdx = mj.value("submeshIndex", 0u);
                    const std::filesystem::path resolved = ModelLoader::ResolvePortablePath(baseDir, rawPath);
                    const std::string cacheKey = resolved.string();

                    auto cacheIt = modelCache.find(cacheKey);
                    if (cacheIt == modelCache.end()) {
                        Scene tempScene;
                        ModelLoadOptions opts;
                        opts.loadGPUTextures = false;
                        const auto loadRes = ModelLoader::LoadModel(tempScene, resolved, opts);
                        if (!loadRes.success) {
                            result.error = "Failed to load referenced mesh model '" + cacheKey + "': " + loadRes.error;
                            Logger::Error("SceneSerializer", result.error);
                            return result;
                        }
                        cacheIt = modelCache.emplace(cacheKey, std::move(tempScene)).first;
                    }

                    if (submeshIdx >= cacheIt->second.meshes.size()) {
                        result.error = "Referenced submeshIndex out of range for '" + cacheKey + "'";
                        Logger::Error("SceneSerializer", result.error);
                        return result;
                    }

                    Mesh mesh = cacheIt->second.meshes[submeshIdx];
                    mesh.name = meshName;
                    mesh.defaultMaterialIndex = defMatIdx;
                    mesh.sourceDesc.sourcePath = resolved.lexically_normal().string();
                    mesh.sourceDesc.submeshIndex = submeshIdx;
                    loaded.AddMesh(std::move(mesh));
                } else if (srcType == "ProceduralSphere") {
                    const float radius = mj.value("radius", 0.5f);
                    if (!std::isfinite(radius) || radius <= 0.0f) {
                        result.error = "Invalid ProceduralSphere radius";
                        Logger::Error("SceneSerializer", result.error);
                        return result;
                    }

                    int64_t stacksVal = 32;
                    if (mj.contains("stacks")) {
                        if (!mj["stacks"].is_number_integer() && !mj["stacks"].is_number_unsigned()) {
                            result.error = "Invalid ProceduralSphere stacks type";
                            Logger::Error("SceneSerializer", result.error);
                            return result;
                        }
                        if (mj["stacks"].is_number_unsigned()) {
                            const uint64_t u = mj["stacks"].get<uint64_t>();
                            if (u > 4096u) {
                                result.error = "ProceduralSphere stacks out of [1..4096] bounds";
                                Logger::Error("SceneSerializer", result.error);
                                return result;
                            }
                            stacksVal = static_cast<int64_t>(u);
                        } else {
                            stacksVal = mj["stacks"].get<int64_t>();
                        }
                    }

                    int64_t slicesVal = 48;
                    if (mj.contains("slices")) {
                        if (!mj["slices"].is_number_integer() && !mj["slices"].is_number_unsigned()) {
                            result.error = "Invalid ProceduralSphere slices type";
                            Logger::Error("SceneSerializer", result.error);
                            return result;
                        }
                        if (mj["slices"].is_number_unsigned()) {
                            const uint64_t u = mj["slices"].get<uint64_t>();
                            if (u > 4096u) {
                                result.error = "ProceduralSphere slices out of [3..4096] bounds";
                                Logger::Error("SceneSerializer", result.error);
                                return result;
                            }
                            slicesVal = static_cast<int64_t>(u);
                        } else {
                            slicesVal = mj["slices"].get<int64_t>();
                        }
                    }

                    if (stacksVal < 1 || stacksVal > 4096 || slicesVal < 3 || slicesVal > 4096) {
                        result.error = "ProceduralSphere stacks/slices out of bounds";
                        Logger::Error("SceneSerializer", result.error);
                        return result;
                    }

                    Mesh mesh = Mesh::CreateUVSphere(
                        radius,
                        static_cast<uint32_t>(stacksVal),
                        static_cast<uint32_t>(slicesVal),
                        meshName);
                    mesh.defaultMaterialIndex = defMatIdx;
                    loaded.AddMesh(std::move(mesh));
                } else if (srcType == "Inline") {
                    if (!mj.contains("positions") || !mj["positions"].is_array() ||
                        !mj.contains("indices") || !mj["indices"].is_array()) {
                        result.error = "Inline mesh '" + meshName + "' missing positions or indices";
                        Logger::Error("SceneSerializer", result.error);
                        return result;
                    }

                    constexpr size_t kMaxInlineVertices = 16u * 1024u * 1024u;
                    constexpr size_t kMaxInlineIndices = 32u * 1024u * 1024u;

                    const auto& posArr = mj["positions"];
                    const size_t vertCount = posArr.size();
                    const size_t idxCount = mj["indices"].size();
                    if (vertCount > kMaxInlineVertices || idxCount > kMaxInlineIndices) {
                        result.error = "Inline mesh '" + meshName + "' exceeds maximum vertex/index count";
                        Logger::Error("SceneSerializer", result.error);
                        return result;
                    }
                    const bool hasNormals = mj.contains("normals") && mj["normals"].is_array() &&
                                            mj["normals"].size() == vertCount;
                    const bool hasUVs = mj.contains("texUVs") && mj["texUVs"].is_array() &&
                                        mj["texUVs"].size() == vertCount;

                    Mesh mesh;
                    mesh.name = meshName;
                    mesh.defaultMaterialIndex = defMatIdx;
                    mesh.sourceDesc.type = MeshSourceType::Inline;
                    mesh.vertices.resize(vertCount);

                    for (size_t i = 0; i < vertCount; ++i) {
                        if (!ReadJsonVec3(posArr[i], mesh.vertices[i].position)) {
                            result.error = "Invalid position in inline mesh '" + meshName + "'";
                            Logger::Error("SceneSerializer", result.error);
                            return result;
                        }
                        if (hasNormals) {
                            if (!ReadJsonVec3(mj["normals"][i], mesh.vertices[i].normal)) {
                                result.error = "Invalid normal in inline mesh '" + meshName + "'";
                                Logger::Error("SceneSerializer", result.error);
                                return result;
                            }
                        } else {
                            mesh.vertices[i].normal = glm::vec3(0.0f, 1.0f, 0.0f);
                        }
                        if (hasUVs) {
                            if (!ReadJsonVec2(mj["texUVs"][i], mesh.vertices[i].texUV)) {
                                result.error = "Invalid texUV in inline mesh '" + meshName + "'";
                                Logger::Error("SceneSerializer", result.error);
                                return result;
                            }
                        }
                    }

                    mesh.indices.reserve(mj["indices"].size());
                    for (const auto& idxJson : mj["indices"]) {
                        if (!idxJson.is_number_unsigned() && !idxJson.is_number_integer()) {
                            result.error = "Invalid index in inline mesh '" + meshName + "'";
                            Logger::Error("SceneSerializer", result.error);
                            return result;
                        }
                        const int64_t rawIdx = idxJson.get<int64_t>();
                        if (rawIdx < 0 || static_cast<size_t>(rawIdx) >= vertCount) {
                            result.error = "Out-of-range vertex index in inline mesh '" + meshName + "'";
                            Logger::Error("SceneSerializer", result.error);
                            return result;
                        }
                        mesh.indices.push_back(static_cast<uint32_t>(rawIdx));
                    }

                    mesh.ComputeBounds();
                    loaded.AddMesh(std::move(mesh));
                } else {
                    result.error = "Unknown mesh sourceType '" + srcType + "'";
                    Logger::Error("SceneSerializer", result.error);
                    return result;
                }
            }
        }

        // 5. Entities
        if (root.contains("entities")) {
            if (!root["entities"].is_array()) {
                result.error = "Invalid entities array";
                Logger::Error("SceneSerializer", result.error);
                return result;
            }

            std::vector<int32_t> parentIndices;
            parentIndices.reserve(root["entities"].size());

            for (const auto& ej : root["entities"]) {
                const std::string entName = ej.value("name", "Entity");
                const int32_t meshIdx = ej.value("meshIndex", Entity::kInvalidIndex);
                const int32_t matIdx = ej.value("materialIndex", Entity::kInvalidIndex);
                const int32_t parentIdx = ej.value("parent", Entity::kInvalidIndex);
                const bool visible = ej.value("visible", true);

                if (meshIdx != Entity::kInvalidIndex &&
                    (meshIdx < 0 || static_cast<size_t>(meshIdx) >= loaded.meshes.size())) {
                    result.error = "Entity '" + entName + "' has out-of-range meshIndex";
                    Logger::Error("SceneSerializer", result.error);
                    return result;
                }
                if (matIdx != Entity::kInvalidIndex &&
                    (matIdx < 0 || static_cast<size_t>(matIdx) >= loaded.materials.size())) {
                    result.error = "Entity '" + entName + "' has out-of-range materialIndex";
                    Logger::Error("SceneSerializer", result.error);
                    return result;
                }

                const uint32_t createdIdx = loaded.CreateEntity(entName, meshIdx, matIdx);
                loaded.entities[createdIdx].visible = visible;
                parentIndices.push_back(parentIdx);

                if (ej.contains("transform") && ej["transform"].is_object()) {
                    const auto& tj = ej["transform"];
                    Transform& tr = loaded.entities[createdIdx].transform;
                    if (tj.contains("position")) {
                        glm::vec3 pos{};
                        if (!ReadJsonVec3(tj["position"], pos)) {
                            result.error = "Invalid entity transform.position";
                            Logger::Error("SceneSerializer", result.error);
                            return result;
                        }
                        tr.SetPosition(pos);
                    }
                    if (tj.contains("rotationQuat")) {
                        glm::quat q{};
                        if (!ReadJsonQuat(tj["rotationQuat"], q)) {
                            result.error = "Invalid entity transform.rotationQuat";
                            Logger::Error("SceneSerializer", result.error);
                            return result;
                        }
                        tr.SetRotation(q);
                    } else if (tj.contains("rotationEulerDeg")) {
                        glm::vec3 euler{};
                        if (!ReadJsonVec3(tj["rotationEulerDeg"], euler)) {
                            result.error = "Invalid entity transform.rotationEulerDeg";
                            Logger::Error("SceneSerializer", result.error);
                            return result;
                        }
                        tr.SetEulerDegrees(euler);
                    }
                    if (tj.contains("scale")) {
                        glm::vec3 scl{};
                        if (!ReadJsonVec3(tj["scale"], scl)) {
                            result.error = "Invalid entity transform.scale";
                            Logger::Error("SceneSerializer", result.error);
                            return result;
                        }
                        tr.SetScale(scl);
                    }
                }
            }

            std::string cycleErr;
            if (!ValidateNoHierarchyCycles(parentIndices, cycleErr)) {
                result.error = cycleErr;
                Logger::Error("SceneSerializer", result.error);
                return result;
            }

            for (uint32_t i = 0; i < static_cast<uint32_t>(parentIndices.size()); ++i) {
                if (parentIndices[i] != Entity::kInvalidIndex) {
                    if (!loaded.SetEntityParent(i, parentIndices[i])) {
                        result.error = "Failed to link entity parent hierarchy";
                        Logger::Error("SceneSerializer", result.error);
                        return result;
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        result.error = std::string("Scene deserialization error: ") + e.what();
        Logger::Error("SceneSerializer", result.error);
        return result;
    }

    loaded.UpdateTransforms();
    loaded.MarkGeometryDirty();
    loaded.MarkMaterialsDirty();
    loaded.MarkEnvironmentDirty();
    loaded.camera.MarkDirty();

    scene = std::move(loaded);
    result.success = true;
    return result;
}

} // namespace RealityTransformer
