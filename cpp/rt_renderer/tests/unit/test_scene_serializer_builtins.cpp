#include "TestHarness.h"
#include "scene/BuiltinScenes.h"
#include "scene/Scene.h"
#include "scene/SceneSerializer.h"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>

using namespace RealityTransformer;

namespace {

bool Vec3Near(const glm::vec3& a, const glm::vec3& b, float eps = 1e-4f) {
    return std::abs(a.x - b.x) <= eps &&
           std::abs(a.y - b.y) <= eps &&
           std::abs(a.z - b.z) <= eps;
}

} // namespace

RT_TEST_CASE(SceneSerializer_RoundTripAndErrorHandling) {
    Scene original;
    RT_EXPECT_TRUE(BuiltinScenes::LoadCornellBox(original));
    original.camera.SetPosition(glm::vec3(0.25f, 1.15f, 3.75f));
    original.camera.SetYawPitch(-85.0f, -5.0f);
    original.camera.SetFovDegrees(52.0f);
    original.camera.SetViewportSize(1600u, 900u);
    original.environment.type = EnvironmentType::ProceduralSky;
    original.environment.skyZenithColor = glm::vec3(0.11f, 0.22f, 0.55f);

    // Add a parent-child pair to test hierarchy round-trip
    const uint32_t parentIdx = original.CreateEntity("ParentGroup");
    original.entities[parentIdx].transform.SetPosition(glm::vec3(1.0f, 2.0f, -1.0f));
    const uint32_t childIdx = original.CreateEntity("ChildNode", 0, 0);
    original.entities[childIdx].transform.SetPosition(glm::vec3(0.0f, 0.5f, 0.0f));
    RT_EXPECT_TRUE(original.SetEntityParent(childIdx, static_cast<int32_t>(parentIdx)));
    original.UpdateTransforms();

    const std::filesystem::path tempJson =
        std::filesystem::temp_directory_path() / "rt_test_scene_roundtrip.json";
    std::error_code ec;
    std::filesystem::remove(tempJson, ec);

    const auto saveRes = SceneSerializer::SaveToFile(original, tempJson);
    RT_EXPECT_TRUE(saveRes.success);
    RT_EXPECT_TRUE(std::filesystem::exists(tempJson, ec));

    Scene reloaded;
    const auto loadRes = SceneSerializer::LoadFromFile(reloaded, tempJson);
    std::filesystem::remove(tempJson, ec);

    RT_EXPECT_TRUE(loadRes.success);
    RT_EXPECT_TRUE(Vec3Near(reloaded.camera.GetPosition(), original.camera.GetPosition()));
    RT_EXPECT_TRUE(std::abs(reloaded.camera.GetFovDegrees() - 52.0f) < 1e-4f);
    RT_EXPECT_EQ(reloaded.camera.GetViewportWidth(), uint32_t{ 1600 });
    RT_EXPECT_EQ(reloaded.camera.GetViewportHeight(), uint32_t{ 900 });
    RT_EXPECT_TRUE(reloaded.environment.type == EnvironmentType::ProceduralSky);
    RT_EXPECT_TRUE(Vec3Near(reloaded.environment.skyZenithColor, original.environment.skyZenithColor));
    RT_EXPECT_EQ(reloaded.materials.size(), original.materials.size());
    RT_EXPECT_EQ(reloaded.meshes.size(), original.meshes.size());
    RT_EXPECT_EQ(reloaded.entities.size(), original.entities.size());
    RT_EXPECT_EQ(reloaded.entities[childIdx].parentIndex, static_cast<int32_t>(parentIdx));
    RT_EXPECT_TRUE(Vec3Near(
        glm::vec3(reloaded.entities[childIdx].transform.GetWorldMatrix()[3]),
        glm::vec3(original.entities[childIdx].transform.GetWorldMatrix()[3])));

    // Accept SkyGradient alias cleanly
    const std::string skyGradientJson = R"({
      "schemaVersion": 1,
      "environment": { "type": "SkyGradient" }
    })";
    Scene aliasScene;
    RT_EXPECT_TRUE(SceneSerializer::DeserializeFromString(aliasScene, skyGradientJson).success);
    RT_EXPECT_TRUE(aliasScene.environment.type == EnvironmentType::ProceduralSky);

    // Reject malformed JSON, bad schemaVersion, cyclic parent, and out-of-range meshIndex
    // without mutating existing target Scene!
    const size_t prevEntityCount = reloaded.entities.size();
    RT_EXPECT_FALSE(SceneSerializer::DeserializeFromString(reloaded, "{ bad json").success);
    RT_EXPECT_EQ(reloaded.entities.size(), prevEntityCount);

    RT_EXPECT_FALSE(SceneSerializer::DeserializeFromString(reloaded, R"({"schemaVersion": 99})").success);
    RT_EXPECT_EQ(reloaded.entities.size(), prevEntityCount);

    const std::string cyclicJson = R"({
      "schemaVersion": 1,
      "entities": [
        { "name": "A", "parent": 1 },
        { "name": "B", "parent": 0 }
      ]
    })";
    RT_EXPECT_FALSE(SceneSerializer::DeserializeFromString(reloaded, cyclicJson).success);
    RT_EXPECT_EQ(reloaded.entities.size(), prevEntityCount);

    const std::string badMeshIdxJson = R"({
      "schemaVersion": 1,
      "entities": [ { "name": "Bad", "meshIndex": 42 } ]
    })";
    RT_EXPECT_FALSE(SceneSerializer::DeserializeFromString(reloaded, badMeshIdxJson).success);
    RT_EXPECT_EQ(reloaded.entities.size(), prevEntityCount);
}

RT_TEST_CASE(SceneSerializer_MalformedSchemaAndSphereOOMBounds) {
    Scene target;
    RT_EXPECT_TRUE(BuiltinScenes::LoadCornellBox(target));
    const size_t prevEntities = target.entities.size();

    // String schemaVersion must fail cleanly without throwing
    const auto strSchemaRes = SceneSerializer::DeserializeFromString(target, R"({"schemaVersion":"1"})");
    RT_EXPECT_FALSE(strSchemaRes.success);
    RT_EXPECT_EQ(target.entities.size(), prevEntities);

    // Float schemaVersion must fail cleanly
    const auto floatSchemaRes = SceneSerializer::DeserializeFromString(target, R"({"schemaVersion":1.5})");
    RT_EXPECT_FALSE(floatSchemaRes.success);
    RT_EXPECT_EQ(target.entities.size(), prevEntities);

    // Huge ProceduralSphere stacks/slices must fail cleanly without std::bad_alloc
    const std::string hugeSphereJson = R"({
      "schemaVersion": 1,
      "meshes": [
        { "sourceType": "ProceduralSphere", "radius": 1.0, "stacks": 100000000, "slices": 100000000 }
      ]
    })";
    const auto hugeRes = SceneSerializer::DeserializeFromString(target, hugeSphereJson);
    RT_EXPECT_FALSE(hugeRes.success);
    RT_EXPECT_EQ(target.entities.size(), prevEntities);

    // Out-of-range small stacks/slices must fail cleanly
    const std::string tinySphereJson = R"({
      "schemaVersion": 1,
      "meshes": [
        { "sourceType": "ProceduralSphere", "radius": 1.0, "stacks": 0, "slices": 2 }
      ]
    })";
    RT_EXPECT_FALSE(SceneSerializer::DeserializeFromString(target, tinySphereJson).success);
    RT_EXPECT_EQ(target.entities.size(), prevEntities);
}

RT_TEST_CASE(BuiltinScenes_CornellBoxGeometryAndMaterials) {
    Scene scene;
    RT_EXPECT_TRUE(BuiltinScenes::LoadCornellBox(scene));
    RT_EXPECT_TRUE(scene.IsGeometryDirty());
    RT_EXPECT_TRUE(scene.IsMaterialsDirty());
    RT_EXPECT_TRUE(scene.IsEnvironmentDirty());

    // Camera at z > 1 facing -Z
    RT_EXPECT_TRUE(scene.camera.GetPosition().z > 1.0f);
    RT_EXPECT_TRUE(scene.camera.GetForward().z < -0.95f);

    bool foundLight = false;
    bool foundMirror = false;
    bool foundGlass = false;
    bool foundRough = false;
    int wallChecks = 0;

    for (const auto& ent : scene.entities) {
        RT_EXPECT_TRUE(ent.meshIndex >= 0 && ent.materialIndex >= 0);
        const Mesh& mesh = scene.meshes[static_cast<size_t>(ent.meshIndex)];
        const Material& mat = scene.materials[static_cast<size_t>(ent.materialIndex)];

        // Check every triangle for non-degeneracy
        for (size_t i = 0; i < mesh.indices.size(); i += 3u) {
            const glm::vec3 p0 = mesh.vertices[mesh.indices[i]].position;
            const glm::vec3 p1 = mesh.vertices[mesh.indices[i + 1u]].position;
            const glm::vec3 p2 = mesh.vertices[mesh.indices[i + 2u]].position;
            const glm::vec3 crossN = glm::cross(p1 - p0, p2 - p0);
            const float area = 0.5f * glm::length(crossN);
            RT_EXPECT_TRUE(area > 1e-7f);

            if (ent.name == "Floor" || ent.name == "Ceiling" ||
                ent.name == "BackWall" || ent.name == "LeftWall" || ent.name == "RightWall") {
                const glm::vec3 centroid = (p0 + p1 + p2) / 3.0f;
                const glm::vec3 toCenter = glm::vec3(0.0f, 1.0f, 0.0f) - centroid;
                RT_EXPECT_TRUE(glm::dot(crossN, toCenter) > 0.0f);
                ++wallChecks;
            } else if (ent.name == "CeilingLight") {
                RT_EXPECT_TRUE(p0.y < 2.0f && p0.y > 1.98f);
                RT_EXPECT_TRUE(glm::dot(glm::normalize(crossN), glm::vec3(0.0f, -1.0f, 0.0f)) > 0.99f);
                RT_EXPECT_TRUE(mat.IsEmissive());
                foundLight = true;
            } else if (ent.name.find("Sphere") != std::string::npos) {
                const glm::vec3 centroid = (p0 + p1 + p2) / 3.0f;
                RT_EXPECT_TRUE(glm::dot(crossN, centroid) > 0.0f);
            }
        }

        if (ent.name == "MirrorSphere") {
            RT_EXPECT_TRUE(mat.metallic >= 0.99f && mat.roughness <= 0.02f);
            foundMirror = true;
        } else if (ent.name == "GlassSphere") {
            RT_EXPECT_TRUE(std::abs(mat.ior - 1.5f) < 1e-3f &&
                           mat.transmission >= 0.99f &&
                           mat.roughness <= 0.02f);
            foundGlass = true;
        } else if (ent.name == "RoughDielectricSphere") {
            RT_EXPECT_TRUE(mat.metallic <= 0.01f &&
                           mat.roughness > 0.30f && mat.roughness < 0.65f &&
                           std::abs(mat.ior - 1.5f) < 1e-3f);
            foundRough = true;
        }
    }

    RT_EXPECT_EQ(wallChecks, 10); // 5 walls * 2 tris each
    RT_EXPECT_TRUE(foundLight);
    RT_EXPECT_TRUE(foundMirror);
    RT_EXPECT_TRUE(foundGlass);
    RT_EXPECT_TRUE(foundRough);
}

RT_TEST_CASE(BuiltinScenes_PBRShowcaseAssetsAndInvariants) {
    Scene invalidTarget;
    RT_EXPECT_FALSE(BuiltinScenes::LoadPBRShowcase(invalidTarget, "/nonexistent/assets/dir"));

    Scene scene;
    RT_EXPECT_TRUE(BuiltinScenes::LoadPBRShowcase(scene, BuiltinScenes::ResolveDefaultAssetsRoot()));
    RT_EXPECT_TRUE(scene.meshes.size() >= size_t{ 4 });
    RT_EXPECT_TRUE(scene.materials.size() >= size_t{ 4 });
    RT_EXPECT_TRUE(scene.environment.type == EnvironmentType::ProceduralSky);

    bool hasMetallic = false;
    bool hasTransmissive = false;
    bool hasEmissive = false;
    bool hasRoughDielectric = false;

    for (const auto& mat : scene.materials) {
        if (mat.metallic >= 0.9f) hasMetallic = true;
        if (mat.transmission >= 0.9f && mat.ior >= 1.4f) hasTransmissive = true;
        if (mat.IsEmissive()) hasEmissive = true;
        if (mat.metallic < 0.1f && mat.transmission < 0.1f && !mat.IsEmissive() && mat.roughness > 0.3f) {
            hasRoughDielectric = true;
        }
    }

    RT_EXPECT_TRUE(hasMetallic);
    RT_EXPECT_TRUE(hasTransmissive);
    RT_EXPECT_TRUE(hasEmissive);
    RT_EXPECT_TRUE(hasRoughDielectric);

    for (const auto& mesh : scene.meshes) {
        RT_EXPECT_TRUE(mesh.localBounds.IsValid());
        for (size_t i = 0; i < mesh.indices.size(); i += 3u) {
            const glm::vec3 p0 = mesh.vertices[mesh.indices[i]].position;
            const glm::vec3 p1 = mesh.vertices[mesh.indices[i + 1u]].position;
            const glm::vec3 p2 = mesh.vertices[mesh.indices[i + 2u]].position;
            const float area = 0.5f * glm::length(glm::cross(p1 - p0, p2 - p0));
            RT_EXPECT_TRUE(area > 1e-7f);
        }
    }

    // Verify SpurGearChrome rests cleanly on PedestalBasalt (world min.y >= 0.20f)
    bool foundGear = false;
    for (const auto& ent : scene.entities) {
        if (ent.meshIndex >= 0 && ent.name.find("SpurGear") != std::string::npos) {
            foundGear = true;
            const Mesh& gearMesh = scene.meshes[static_cast<size_t>(ent.meshIndex)];
            const glm::mat4& world = ent.transform.GetWorldMatrix();
            float worldMinY = 1e30f;
            for (const auto& v : gearMesh.vertices) {
                const glm::vec4 wp = world * glm::vec4(v.position, 1.0f);
                worldMinY = std::min(worldMinY, wp.y);
            }
            RT_EXPECT_TRUE(worldMinY >= 0.20f);
        }
    }
    RT_EXPECT_TRUE(foundGear);
}
