#include "scene/BuiltinScenes.h"

#include "core/Logger.h"
#include "scene/ModelLoader.h"
#include "scene/Scene.h"

#include <array>

namespace RealityTransformer::BuiltinScenes {

namespace {

Mesh CreateCornellQuad(
    std::string name,
    const glm::vec3& v0,
    const glm::vec3& v1,
    const glm::vec3& v2,
    const glm::vec3& v3,
    const glm::vec3& normal,
    int32_t defaultMaterialIndex)
{
    Mesh mesh;
    mesh.name = std::move(name);
    mesh.defaultMaterialIndex = defaultMaterialIndex;
    mesh.sourceDesc.type = MeshSourceType::Inline;

    mesh.vertices = {
        Vertex{ v0, normal, glm::vec2(0.0f, 0.0f) },
        Vertex{ v1, normal, glm::vec2(1.0f, 0.0f) },
        Vertex{ v2, normal, glm::vec2(1.0f, 1.0f) },
        Vertex{ v3, normal, glm::vec2(0.0f, 1.0f) }
    };
    mesh.indices = { 0u, 1u, 2u, 0u, 2u, 3u };
    mesh.ComputeBounds();
    return mesh;
}

} // namespace

std::filesystem::path ResolveDefaultAssetsRoot() {
    std::error_code ec;
    const std::filesystem::path cwd = std::filesystem::current_path(ec);
    if (!ec) {
        const std::filesystem::path localAssets = cwd / "assets";
        if (std::filesystem::exists(localAssets / "models", ec)) {
            return localAssets.lexically_normal();
        }
        const std::filesystem::path parentAssets = cwd.parent_path() / "assets";
        if (std::filesystem::exists(parentAssets / "models", ec)) {
            return parentAssets.lexically_normal();
        }
    }

#ifdef REALITY_ASSETS_DIR
    {
        const std::filesystem::path compiledAssets(REALITY_ASSETS_DIR);
        if (std::filesystem::exists(compiledAssets / "models", ec)) {
            return compiledAssets.lexically_normal();
        }
    }
#endif

#ifdef REALITY_SOURCE_DIR
    {
        const std::filesystem::path sourceAssets = std::filesystem::path(REALITY_SOURCE_DIR) / "assets";
        if (std::filesystem::exists(sourceAssets / "models", ec)) {
            return sourceAssets.lexically_normal();
        }
    }
#endif

    return std::filesystem::path("assets");
}

bool LoadCornellBox(Scene& scene) {
    Scene loaded;

    // Materials
    Material whiteMatte;
    whiteMatte.name = "Cornell_WhiteMatte";
    whiteMatte.albedo = glm::vec3(0.725f, 0.710f, 0.680f);
    whiteMatte.roughness = 0.90f;
    whiteMatte.metallic = 0.0f;
    whiteMatte.ior = 1.5f;
    const uint32_t whiteMatIdx = loaded.AddMaterial(std::move(whiteMatte));

    Material redWall;
    redWall.name = "Cornell_RedWall";
    redWall.albedo = glm::vec3(0.630f, 0.065f, 0.050f);
    redWall.roughness = 0.90f;
    redWall.metallic = 0.0f;
    redWall.ior = 1.5f;
    const uint32_t redMatIdx = loaded.AddMaterial(std::move(redWall));

    Material greenWall;
    greenWall.name = "Cornell_GreenWall";
    greenWall.albedo = glm::vec3(0.140f, 0.450f, 0.091f);
    greenWall.roughness = 0.90f;
    greenWall.metallic = 0.0f;
    greenWall.ior = 1.5f;
    const uint32_t greenMatIdx = loaded.AddMaterial(std::move(greenWall));

    Material ceilingLight;
    ceilingLight.name = "Cornell_CeilingLight";
    ceilingLight.albedo = glm::vec3(1.0f, 1.0f, 1.0f);
    ceilingLight.roughness = 1.0f;
    ceilingLight.metallic = 0.0f;
    ceilingLight.emissionColor = glm::vec3(1.0f, 0.92f, 0.78f);
    ceilingLight.emissionStrength = 14.0f;
    const uint32_t lightMatIdx = loaded.AddMaterial(std::move(ceilingLight));

    Material mirrorSphereMat;
    mirrorSphereMat.name = "Cornell_MirrorSphere";
    mirrorSphereMat.albedo = glm::vec3(0.95f, 0.95f, 0.96f);
    mirrorSphereMat.roughness = 0.01f;
    mirrorSphereMat.metallic = 1.0f;
    mirrorSphereMat.ior = 1.5f;
    const uint32_t mirrorMatIdx = loaded.AddMaterial(std::move(mirrorSphereMat));

    Material glassSphereMat;
    glassSphereMat.name = "Cornell_GlassSphere";
    glassSphereMat.albedo = glm::vec3(0.98f, 0.99f, 1.00f);
    glassSphereMat.roughness = 0.01f;
    glassSphereMat.metallic = 0.0f;
    glassSphereMat.ior = 1.5f;
    glassSphereMat.transmission = 1.0f;
    glassSphereMat.absorptionDensity = 0.05f;
    const uint32_t glassMatIdx = loaded.AddMaterial(std::move(glassSphereMat));

    Material roughDielectricMat;
    roughDielectricMat.name = "Cornell_RoughDielectricSphere";
    roughDielectricMat.albedo = glm::vec3(0.25f, 0.55f, 0.85f);
    roughDielectricMat.roughness = 0.45f;
    roughDielectricMat.metallic = 0.0f;
    roughDielectricMat.ior = 1.5f;
    const uint32_t roughMatIdx = loaded.AddMaterial(std::move(roughDielectricMat));

    // Room Walls ([-1, 1] x [0, 2] x [-1, 1], inward-wound CCW)
    const uint32_t floorMeshIdx = loaded.AddMesh(CreateCornellQuad(
        "Cornell_Floor",
        glm::vec3(-1.0f, 0.0f,  1.0f),
        glm::vec3( 1.0f, 0.0f,  1.0f),
        glm::vec3( 1.0f, 0.0f, -1.0f),
        glm::vec3(-1.0f, 0.0f, -1.0f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        static_cast<int32_t>(whiteMatIdx)));
    loaded.CreateEntity("Floor", static_cast<int32_t>(floorMeshIdx), static_cast<int32_t>(whiteMatIdx));

    const uint32_t ceilingMeshIdx = loaded.AddMesh(CreateCornellQuad(
        "Cornell_Ceiling",
        glm::vec3(-1.0f, 2.0f, -1.0f),
        glm::vec3( 1.0f, 2.0f, -1.0f),
        glm::vec3( 1.0f, 2.0f,  1.0f),
        glm::vec3(-1.0f, 2.0f,  1.0f),
        glm::vec3(0.0f, -1.0f, 0.0f),
        static_cast<int32_t>(whiteMatIdx)));
    loaded.CreateEntity("Ceiling", static_cast<int32_t>(ceilingMeshIdx), static_cast<int32_t>(whiteMatIdx));

    const uint32_t backWallMeshIdx = loaded.AddMesh(CreateCornellQuad(
        "Cornell_BackWall",
        glm::vec3(-1.0f, 0.0f, -1.0f),
        glm::vec3( 1.0f, 0.0f, -1.0f),
        glm::vec3( 1.0f, 2.0f, -1.0f),
        glm::vec3(-1.0f, 2.0f, -1.0f),
        glm::vec3(0.0f, 0.0f, 1.0f),
        static_cast<int32_t>(whiteMatIdx)));
    loaded.CreateEntity("BackWall", static_cast<int32_t>(backWallMeshIdx), static_cast<int32_t>(whiteMatIdx));

    const uint32_t leftWallMeshIdx = loaded.AddMesh(CreateCornellQuad(
        "Cornell_LeftWall",
        glm::vec3(-1.0f, 0.0f,  1.0f),
        glm::vec3(-1.0f, 0.0f, -1.0f),
        glm::vec3(-1.0f, 2.0f, -1.0f),
        glm::vec3(-1.0f, 2.0f,  1.0f),
        glm::vec3(1.0f, 0.0f, 0.0f),
        static_cast<int32_t>(redMatIdx)));
    loaded.CreateEntity("LeftWall", static_cast<int32_t>(leftWallMeshIdx), static_cast<int32_t>(redMatIdx));

    const uint32_t rightWallMeshIdx = loaded.AddMesh(CreateCornellQuad(
        "Cornell_RightWall",
        glm::vec3(1.0f, 0.0f, -1.0f),
        glm::vec3(1.0f, 0.0f,  1.0f),
        glm::vec3(1.0f, 2.0f,  1.0f),
        glm::vec3(1.0f, 2.0f, -1.0f),
        glm::vec3(-1.0f, 0.0f, 0.0f),
        static_cast<int32_t>(greenMatIdx)));
    loaded.CreateEntity("RightWall", static_cast<int32_t>(rightWallMeshIdx), static_cast<int32_t>(greenMatIdx));

    const uint32_t lightMeshIdx = loaded.AddMesh(CreateCornellQuad(
        "Cornell_CeilingLightQuad",
        glm::vec3(-0.35f, 1.995f, -0.35f),
        glm::vec3( 0.35f, 1.995f, -0.35f),
        glm::vec3( 0.35f, 1.995f,  0.35f),
        glm::vec3(-0.35f, 1.995f,  0.35f),
        glm::vec3(0.0f, -1.0f, 0.0f),
        static_cast<int32_t>(lightMatIdx)));
    loaded.CreateEntity("CeilingLight", static_cast<int32_t>(lightMeshIdx), static_cast<int32_t>(lightMatIdx));

    // Three central r=0.30 spheres resting flush on floor Y=0
    const uint32_t mirrorSphereMeshIdx = loaded.AddMesh(Mesh::CreateUVSphere(0.30f, 32u, 48u, "MirrorSphereMesh"));
    const uint32_t mirrorEntIdx = loaded.CreateEntity(
        "MirrorSphere", static_cast<int32_t>(mirrorSphereMeshIdx), static_cast<int32_t>(mirrorMatIdx));
    loaded.entities[mirrorEntIdx].transform.SetPosition(glm::vec3(-0.50f, 0.30f, -0.20f));

    const uint32_t glassSphereMeshIdx = loaded.AddMesh(Mesh::CreateUVSphere(0.30f, 32u, 48u, "GlassSphereMesh"));
    const uint32_t glassEntIdx = loaded.CreateEntity(
        "GlassSphere", static_cast<int32_t>(glassSphereMeshIdx), static_cast<int32_t>(glassMatIdx));
    loaded.entities[glassEntIdx].transform.SetPosition(glm::vec3(0.00f, 0.30f, 0.28f));

    const uint32_t roughSphereMeshIdx = loaded.AddMesh(Mesh::CreateUVSphere(0.30f, 32u, 48u, "RoughDielectricSphereMesh"));
    const uint32_t roughEntIdx = loaded.CreateEntity(
        "RoughDielectricSphere", static_cast<int32_t>(roughSphereMeshIdx), static_cast<int32_t>(roughMatIdx));
    loaded.entities[roughEntIdx].transform.SetPosition(glm::vec3(0.50f, 0.30f, -0.20f));

    // Environment & Camera
    loaded.environment.type = EnvironmentType::SolidColor;
    loaded.environment.skyZenithColor = glm::vec3(0.02f, 0.02f, 0.03f);
    loaded.environment.skyHorizonColor = glm::vec3(0.04f, 0.04f, 0.05f);
    loaded.environment.groundColor = glm::vec3(0.01f, 0.01f, 0.01f);
    loaded.environment.intensity = 0.0f;

    loaded.camera.SetPosition(glm::vec3(0.0f, 1.0f, 3.60f));
    loaded.camera.SetYawPitch(-90.0f, 0.0f);
    loaded.camera.SetFovDegrees(45.0f);
    loaded.camera.SetNearFar(0.05f, 50.0f);

    loaded.UpdateTransforms();
    loaded.MarkGeometryDirty();
    loaded.MarkMaterialsDirty();
    loaded.MarkEnvironmentDirty();
    loaded.camera.MarkDirty();

    scene = std::move(loaded);
    return true;
}

bool LoadPBRShowcase(Scene& scene, const std::filesystem::path& assetsRoot) {
    const std::filesystem::path modelsDir = assetsRoot / "models";
    std::error_code ec;
    if (!std::filesystem::exists(modelsDir, ec) || !std::filesystem::is_directory(modelsDir, ec)) {
        Logger::Error("BuiltinScenes", "PBR Showcase models directory missing: '" + modelsDir.string() + "'");
        return false;
    }

    struct AssetPlacement {
        const char* filename;
        glm::vec3 position;
        glm::vec3 rotationDeg;
        float scale;
    };

    const std::array<AssetPlacement, 5> placements = {{
        { "showcase_pedestal.obj", glm::vec3( 0.00f, 0.00f,  0.00f), glm::vec3( 0.0f,   0.0f, 0.0f), 1.0f },
        { "showcase_torus.obj",    glm::vec3(-0.85f, 0.62f,  0.05f), glm::vec3(35.0f,  20.0f, 0.0f), 1.0f },
        { "showcase_chalice.obj",  glm::vec3( 0.00f, 0.20f,  0.25f), glm::vec3( 0.0f,   0.0f, 0.0f), 1.0f },
        { "showcase_gear.obj",     glm::vec3( 0.85f, 0.62f, -0.10f), glm::vec3(18.0f, -25.0f, 0.0f), 1.0f },
        { "showcase_lights.obj",   glm::vec3( 0.00f, 0.00f,  0.00f), glm::vec3( 0.0f,   0.0f, 0.0f), 1.0f }
    }};

    Scene loaded;
    for (const auto& item : placements) {
        const std::filesystem::path objPath = modelsDir / item.filename;
        ModelLoadOptions opts;
        opts.loadGPUTextures = false;
        opts.rootTranslation = item.position;
        opts.rootRotationEulerDeg = item.rotationDeg;
        opts.uniformScale = item.scale;

        const ModelLoadResult res = ModelLoader::LoadObj(loaded, objPath, opts);
        if (!res.success) {
            Logger::Error("BuiltinScenes", "Failed to load PBR Showcase asset '" + objPath.string() + "': " + res.error);
            return false;
        }
    }

    loaded.environment.type = EnvironmentType::ProceduralSky;
    loaded.environment.skyZenithColor = glm::vec3(0.12f, 0.28f, 0.62f);
    loaded.environment.skyHorizonColor = glm::vec3(0.75f, 0.82f, 0.92f);
    loaded.environment.groundColor = glm::vec3(0.10f, 0.10f, 0.12f);
    loaded.environment.intensity = 1.0f;

    loaded.camera.SetPosition(glm::vec3(0.0f, 1.85f, 4.60f));
    loaded.camera.SetYawPitch(-90.0f, -13.5f);
    loaded.camera.SetFovDegrees(45.0f);
    loaded.camera.SetNearFar(0.05f, 150.0f);

    loaded.UpdateTransforms();
    loaded.MarkGeometryDirty();
    loaded.MarkMaterialsDirty();
    loaded.MarkEnvironmentDirty();
    loaded.camera.MarkDirty();

    scene = std::move(loaded);
    return true;
}

} // namespace RealityTransformer::BuiltinScenes
