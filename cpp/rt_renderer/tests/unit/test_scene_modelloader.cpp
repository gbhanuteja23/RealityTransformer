#include "TestHarness.h"
#include "scene/BuiltinScenes.h"
#include "scene/ModelLoader.h"
#include "scene/Scene.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace RealityTransformer;

namespace {

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& name) {
        dir = std::filesystem::temp_directory_path() / name;
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

template <typename T>
void AppendBytes(std::vector<uint8_t>& buf, const T& val) {
    const size_t oldSize = buf.size();
    buf.resize(oldSize + sizeof(T));
    std::memcpy(buf.data() + oldSize, &val, sizeof(T));
}

} // namespace

RT_TEST_CASE(ModelLoader_OBJShowcaseAndMissingNormals) {
    const std::filesystem::path assetsRoot = BuiltinScenes::ResolveDefaultAssetsRoot();
    const std::filesystem::path modelsDir = assetsRoot / "models";

    const char* files[] = {
        "showcase_pedestal.obj",
        "showcase_torus.obj",
        "showcase_chalice.obj",
        "showcase_gear.obj",
        "showcase_lights.obj"
    };

    for (const char* fname : files) {
        Scene scene;
        const auto res = ModelLoader::LoadObj(scene, modelsDir / fname);
        RT_EXPECT_TRUE(res.success);
        RT_EXPECT_TRUE(!res.createdMeshes.empty());
        RT_EXPECT_TRUE(!res.createdMaterials.empty());

        for (const uint32_t mIdx : res.createdMeshes) {
            const Mesh& m = scene.meshes[mIdx];
            RT_EXPECT_TRUE(!m.vertices.empty());
            RT_EXPECT_TRUE(m.indices.size() >= 3u);
            for (size_t i = 0; i < m.indices.size(); i += 3u) {
                const auto& p0 = m.vertices[m.indices[i]].position;
                const auto& p1 = m.vertices[m.indices[i + 1]].position;
                const auto& p2 = m.vertices[m.indices[i + 2]].position;
                const float area = 0.5f * glm::length(glm::cross(p1 - p0, p2 - p0));
                RT_EXPECT_TRUE(area > 1e-7f);
            }
            for (const auto& v : m.vertices) {
                RT_EXPECT_TRUE(std::abs(glm::length(v.normal) - 1.0f) < 1e-2f);
            }
        }
    }

    // Missing normals + multi-material OBJ + Windows backslash path normalization
    TempDirGuard tmp("rt_test_obj_missing_normals");
    {
        std::ofstream mtl(tmp.dir / "test.mtl");
        mtl << "newmtl RedMat\nKd 0.9 0.1 0.1\nNs 120.0\n\n"
            << "newmtl EmissiveMat\nKd 1 1 1\nKe 4.0 2.0 0.0\n";
    }
    {
        std::ofstream obj(tmp.dir / "tri.obj");
        obj << "mtllib test.mtl\n"
            << "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
            << "usemtl RedMat\nf 1 2 3\n"
            << "usemtl EmissiveMat\nf 2 4 3\n";
    }

    Scene scene;
    const auto res = ModelLoader::LoadObj(scene, tmp.dir / "tri.obj");
    RT_EXPECT_TRUE(res.success);
    RT_EXPECT_EQ(res.createdMeshes.size(), size_t{ 2 });
    RT_EXPECT_EQ(res.createdMaterials.size(), size_t{ 2 });
    RT_EXPECT_TRUE(scene.materials[1].IsEmissive());
    RT_EXPECT_TRUE(std::abs(scene.materials[1].emissionStrength - 4.0f) < 1e-4f);
    // Generated normals must be unit +Z
    for (const uint32_t mIdx : res.createdMeshes) {
        for (const auto& v : scene.meshes[mIdx].vertices) {
            RT_EXPECT_TRUE(std::abs(v.normal.z - 1.0f) < 1e-4f);
        }
    }

    // Portable path resolution on Windows backslashes
    const auto normalized = ModelLoader::ResolvePortablePath(
        tmp.dir, "textures\\sub\\albedo%20map.png");
    RT_EXPECT_CONTAINS(normalized.generic_string(), "textures/sub/albedo map.png");

    // Non-existent file fails cleanly
    Scene badScene;
    const auto failRes = ModelLoader::LoadObj(badScene, tmp.dir / "does_not_exist.obj");
    RT_EXPECT_FALSE(failRes.success);
}

RT_TEST_CASE(ModelLoader_GLTF_OpenGLProj7Regressions) {
    TempDirGuard tmp("rt_test_gltf_regressions");

    // Build binary buffer testing:
    // - Interleaved positions (offset 0) + UVs (offset 12) with byteStride = 20
    // - Prim 0: 3 vertices, UVs [(0.25, 0.25), (0.75, 0.25), (0.5, 0.8)], UNSIGNED_BYTE (5121) indices
    // - Prim 1: 3 vertices, NO NORMAL, NO TEXCOORD_0, NO indices (non-indexed sequential)
    std::vector<uint8_t> bin;

    // Prim 0 interleaved (3 * 20 = 60 bytes, at offset 0)
    const float prim0Pos[3][3] = { {0,0,0}, {1,0,0}, {0,1,0} };
    const float prim0UV[3][2]  = { {0.25f, 0.25f}, {0.75f, 0.25f}, {0.5f, 0.8f} };
    for (int i = 0; i < 3; ++i) {
        AppendBytes(bin, prim0Pos[i][0]);
        AppendBytes(bin, prim0Pos[i][1]);
        AppendBytes(bin, prim0Pos[i][2]);
        AppendBytes(bin, prim0UV[i][0]);
        AppendBytes(bin, prim0UV[i][1]);
    }
    const size_t prim0IdxOffset = bin.size(); // 60
    const uint8_t u8Indices[3] = { 0u, 1u, 2u };
    for (uint8_t idx : u8Indices) {
        AppendBytes(bin, idx);
    }
    while (bin.size() % 4 != 0) {
        bin.push_back(0u);
    }
    const size_t prim1PosOffset = bin.size(); // 64
    const float prim1Pos[3][3] = { {0,0,1}, {2,0,1}, {0,2,1} };
    for (int i = 0; i < 3; ++i) {
        AppendBytes(bin, prim1Pos[i][0]);
        AppendBytes(bin, prim1Pos[i][1]);
        AppendBytes(bin, prim1Pos[i][2]);
    }

    {
        std::ofstream binOut(tmp.dir / "data.bin", std::ios::binary);
        binOut.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }

    // Scene root is node 1 (NOT node 0!), parent node 1 translates (10, 0, 0), child node 0 uses matrix
    {
        std::ofstream gltfOut(tmp.dir / "regression.gltf");
        gltfOut << R"({
  "asset": { "version": "2.0" },
  "scene": 0,
  "scenes": [ { "nodes": [1] } ],
  "nodes": [
    {
      "name": "ChildMatrixNode",
      "mesh": 0,
      "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,5,0,1]
    },
    {
      "name": "RootNode",
      "translation": [10.0, 0.0, 0.0],
      "children": [0]
    }
  ],
  "materials": [
    {
      "name": "MatA",
      "pbrMetallicRoughness": {
        "baseColorFactor": [0.9, 0.2, 0.1, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.4
      }
    },
    {
      "name": "MatB_Glass",
      "alphaMode": "BLEND",
      "pbrMetallicRoughness": {
        "baseColorFactor": [0.8, 0.9, 1.0, 0.25],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.02
      },
      "extensions": {
        "KHR_materials_ior": { "ior": 1.52 }
      }
    }
  ],
  "meshes": [
    {
      "name": "MultiPrimMesh",
      "primitives": [
        {
          "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
          "indices": 2,
          "material": 0
        },
        {
          "attributes": { "POSITION": 3 },
          "material": 1
        }
      ]
    }
  ],
  "buffers": [
    { "uri": "data.bin", "byteLength": )" << bin.size() << R"( }
  ],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 60, "byteStride": 20 },
    { "buffer": 0, "byteOffset": )" << prim0IdxOffset << R"(, "byteLength": 3 },
    { "buffer": 0, "byteOffset": )" << prim1PosOffset << R"(, "byteLength": 36 }
  ],
  "accessors": [
    { "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
    { "bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 3, "type": "VEC2" },
    { "bufferView": 1, "byteOffset": 0, "componentType": 5121, "count": 3, "type": "SCALAR" },
    { "bufferView": 2, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3" }
  ]
})";
    }

    Scene scene;
    const auto res = ModelLoader::LoadGltf(scene, tmp.dir / "regression.gltf");
    RT_EXPECT_TRUE(res.success);
    RT_EXPECT_EQ(res.createdMeshes.size(), size_t{ 2 });
    RT_EXPECT_EQ(res.createdMaterials.size(), size_t{ 2 });

    // Prim 0: UV flipped to bottom-left (1.0 - 0.8 == 0.2), interleaved positions intact, auto normal +Z
    const Mesh& prim0 = scene.meshes[res.createdMeshes[0]];
    RT_EXPECT_EQ(prim0.vertices.size(), size_t{ 3 });
    RT_EXPECT_EQ(prim0.indices.size(), size_t{ 3 });
    RT_EXPECT_TRUE(std::abs(prim0.vertices[2].texUV.y - 0.2f) < 1e-4f);
    RT_EXPECT_TRUE(std::abs(prim0.vertices[0].normal.z - 1.0f) < 1e-4f);

    // Prim 1: non-indexed sequential [0, 1, 2], default UV (0, 0), auto normal +Z
    const Mesh& prim1 = scene.meshes[res.createdMeshes[1]];
    RT_EXPECT_EQ(prim1.indices.size(), size_t{ 3 });
    RT_EXPECT_EQ(prim1.indices[0], uint32_t{ 0 });
    RT_EXPECT_EQ(prim1.indices[1], uint32_t{ 1 });
    RT_EXPECT_EQ(prim1.indices[2], uint32_t{ 2 });
    RT_EXPECT_EQ(prim1.vertices[0].texUV.x, 0.0f);
    RT_EXPECT_EQ(prim1.vertices[0].texUV.y, 0.0f);

    // Glass BLEND fallback + KHR_materials_ior
    RT_EXPECT_TRUE(std::abs(scene.materials[1].transmission - 0.75f) < 1e-3f);
    RT_EXPECT_TRUE(std::abs(scene.materials[1].ior - 1.52f) < 1e-3f);

    // Hierarchy: RootNode (10,0,0) -> ChildMatrixNode (0,5,0) => world pos (10, 5, 0), NO 180° X-flip!
    bool foundChild = false;
    for (const auto& ent : scene.entities) {
        if (ent.name == "ChildMatrixNode") {
            foundChild = true;
            const glm::vec3 worldPos(ent.transform.GetWorldMatrix()[3]);
            RT_EXPECT_TRUE(std::abs(worldPos.x - 10.0f) < 1e-4f);
            RT_EXPECT_TRUE(std::abs(worldPos.y - 5.0f) < 1e-4f);
            RT_EXPECT_TRUE(std::abs(worldPos.z) < 1e-4f);
        }
    }
    RT_EXPECT_TRUE(foundChild);
}

RT_TEST_CASE(ModelLoader_GLTF_HalTejasAsset) {
    const std::filesystem::path gltfPath =
        std::filesystem::path(REALITY_SOURCE_DIR) /
        "legacy_samples/OpenGLProj6/models/hal_tejas/scene.gltf";

    if (!std::filesystem::exists(gltfPath)) {
        // legacy_samples/ excluded from lean monorepo import
        return;
    }

    Scene scene;
    const auto res = ModelLoader::LoadGltf(scene, gltfPath);
    RT_EXPECT_TRUE(res.success);
    RT_EXPECT_EQ(res.createdMeshes.size(), size_t{ 2 });
    RT_EXPECT_EQ(res.createdMaterials.size(), size_t{ 2 });
    RT_EXPECT_EQ(scene.meshes[0].vertices.size(), size_t{ 12017 });
    RT_EXPECT_EQ(scene.meshes[1].vertices.size(), size_t{ 86 });
    RT_EXPECT_TRUE(scene.meshes[0].localBounds.IsValid());
    RT_EXPECT_TRUE(scene.meshes[1].localBounds.IsValid());
    RT_EXPECT_TRUE((scene.materials[0].flags & MaterialFlags::HasAlbedoTexture) != 0u);
    RT_EXPECT_TRUE((scene.materials[0].flags & MaterialFlags::HasNormalTexture) != 0u);
    RT_EXPECT_TRUE((scene.materials[0].flags & MaterialFlags::HasMetallicRoughnessTex) != 0u);
    // Glass canopy BLEND fallback
    RT_EXPECT_TRUE(scene.materials[1].transmission > 0.5f);
}

RT_TEST_CASE(ModelLoader_LoadTextureSafeNoGLContext) {
    // Calling LoadTextureSafe without an active GL context / gladLoadGL must return nullopt cleanly (no SIGSEGV)
    TempDirGuard tmp("rt_test_no_gl_tex");
    const std::filesystem::path imgPath = tmp.dir / "dummy.png";
    {
        // Minimal 1x1 RGBA PNG header+payload (or nonexistent/invalid; must still fail safely before GL call)
        static const uint8_t kPng1x1[] = {
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
            0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
            0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
            0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41,
            0x54, 0x78, 0x9C, 0x63, 0x00, 0x01, 0x00, 0x00,
            0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00,
            0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE,
            0x42, 0x60, 0x82
        };
        std::ofstream out(imgPath, std::ios::binary);
        out.write(reinterpret_cast<const char*>(kPng1x1), sizeof(kPng1x1));
    }

    const auto tex = ModelLoader::LoadTextureSafe(imgPath, true);
    RT_EXPECT_FALSE(tex.has_value());
}

RT_TEST_CASE(ModelLoader_GLTF_MalformedAndOverflowSafety) {
    TempDirGuard tmp("rt_test_gltf_safety");

    // 36-byte buffer (3 VEC3 float vertices) + 6-byte index buffer
    std::vector<uint8_t> bin;
    const float verts[3][3] = { {0,0,0}, {1,0,0}, {0,1,0} };
    for (int i = 0; i < 3; ++i) {
        AppendBytes(bin, verts[i][0]);
        AppendBytes(bin, verts[i][1]);
        AppendBytes(bin, verts[i][2]);
    }
    const float zeroNorms[3][3] = { {0,0,0}, {0,0,0}, {0,0,0} };
    for (int i = 0; i < 3; ++i) {
        AppendBytes(bin, zeroNorms[i][0]);
        AppendBytes(bin, zeroNorms[i][1]);
        AppendBytes(bin, zeroNorms[i][2]);
    }
    const uint16_t oobIndices[3] = { 0u, 1u, 9999u };
    for (uint16_t idx : oobIndices) {
        AppendBytes(bin, idx);
    }
    {
        std::ofstream out(tmp.dir / "buf.bin", std::ios::binary);
        out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }

    auto runGltfCase = [&](const std::string& fname, const std::string& jsonBody) -> ModelLoadResult {
        const std::filesystem::path p = tmp.dir / fname;
        {
            std::ofstream out(p);
            out << jsonBody;
        }
        Scene s;
        return ModelLoader::LoadGltf(s, p);
    };

    // 6 malformed field-type cases (must return success=false, never throw)
    RT_EXPECT_FALSE(runGltfCase("mal_str_comp.gltf", R"({
        "asset":{"version":"2.0"},
        "buffers":[{"uri":"buf.bin","byteLength":78}],
        "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":"FLOAT","count":3,"type":"VEC3"}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]
    })").success);

    RT_EXPECT_FALSE(runGltfCase("mal_bv_no_buf.gltf", R"({
        "asset":{"version":"2.0"},
        "buffers":[{"uri":"buf.bin","byteLength":78}],
        "bufferViews":[{"byteOffset":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]
    })").success);

    RT_EXPECT_FALSE(runGltfCase("mal_null_mesh.gltf", R"({
        "asset":{"version":"2.0"},
        "buffers":[{"uri":"buf.bin","byteLength":78}],
        "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "nodes":[{"mesh":null}],
        "scenes":[{"nodes":[0]}],
        "scene":0
    })").success);

    RT_EXPECT_FALSE(runGltfCase("mal_null_buf.gltf", R"({
        "asset":{"version":"2.0"},
        "buffers":[null],
        "meshes":[]
    })").success);

    RT_EXPECT_FALSE(runGltfCase("mal_str_pos.gltf", R"({
        "asset":{"version":"2.0"},
        "buffers":[{"uri":"buf.bin","byteLength":78}],
        "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":"zero"}}]}]
    })").success);

    RT_EXPECT_FALSE(runGltfCase("mal_str_scene.gltf", R"({
        "asset":{"version":"2.0"},
        "buffers":[{"uri":"buf.bin","byteLength":78}],
        "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "nodes":[{"mesh":0}],
        "scenes":[{"nodes":[0]}],
        "scene":"0"
    })").success);

    // 64-bit integer count overflow in ResolveGltfAccessor (count * stride wraps to 0)
    RT_EXPECT_FALSE(runGltfCase("overflow_count.gltf", R"({
        "asset":{"version":"2.0"},
        "buffers":[{"uri":"buf.bin","byteLength":78}],
        "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":1537228672809129302,"type":"VEC3"}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]
    })").success);

    // Omitted bufferView huge zero-fill count must fail cleanly instead of bad_alloc/length_error
    RT_EXPECT_FALSE(runGltfCase("overflow_zerofill.gltf", R"({
        "asset":{"version":"2.0"},
        "buffers":[{"uri":"buf.bin","byteLength":78}],
        "accessors":[{"componentType":5126,"count":1537228672809129302,"type":"VEC3"}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]
    })").success);

    // Out-of-bounds vertex index (9999 >= 3) must fail cleanly
    RT_EXPECT_FALSE(runGltfCase("oob_index.gltf", R"({
        "asset":{"version":"2.0"},
        "buffers":[{"uri":"buf.bin","byteLength":78}],
        "bufferViews":[
            {"buffer":0,"byteOffset":0,"byteLength":36},
            {"buffer":0,"byteOffset":72,"byteLength":6}
        ],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
            {"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}
        ],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]
    })").success);

    // Zero-length glTF normals must fall back safely without NaN
    {
        const std::filesystem::path p = tmp.dir / "zero_normal.gltf";
        std::ofstream out(p);
        out << R"({
            "asset":{"version":"2.0"},
            "buffers":[{"uri":"buf.bin","byteLength":78}],
            "bufferViews":[
                {"buffer":0,"byteOffset":0,"byteLength":36},
                {"buffer":0,"byteOffset":36,"byteLength":36}
            ],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
                {"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}
            ],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1}}]}]
        })";
        out.close();

        Scene s;
        const auto res = ModelLoader::LoadGltf(s, p);
        RT_EXPECT_TRUE(res.success);
        RT_EXPECT_EQ(res.createdMeshes.size(), size_t{ 1 });
        for (const auto& v : s.meshes[res.createdMeshes[0]].vertices) {
            RT_EXPECT_TRUE(std::isfinite(v.normal.x) && std::isfinite(v.normal.y) && std::isfinite(v.normal.z));
            RT_EXPECT_TRUE(std::abs(glm::length(v.normal) - 1.0f) < 1e-4f);
        }
    }
}

RT_TEST_CASE(ModelLoader_OBJ_WinMtllibAndPartialOOBFace) {
    TempDirGuard tmp("rt_test_obj_win_mtllib");
    std::filesystem::create_directories(tmp.dir / "mats");
    {
        std::ofstream mtl(tmp.dir / "mats" / "win.mtl");
        mtl << "newmtl WinMtl\n"
            << "Kd 0.2 0.8 0.3\n"
            << "Pr 0.15\n";
    }
    {
        std::ofstream obj(tmp.dir / "win_test.obj");
        obj << "mtllib mats\\win.mtl\n"
            << "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            << "usemtl WinMtl\n"
            << "f 1 2 9999\n"
            << "f 1 2 3\n";
    }

    Scene scene;
    const auto res = ModelLoader::LoadObj(scene, tmp.dir / "win_test.obj");
    RT_EXPECT_TRUE(res.success);
    RT_EXPECT_EQ(res.createdMeshes.size(), size_t{ 1 });
    RT_EXPECT_EQ(res.createdMaterials.size(), size_t{ 1 });
    RT_EXPECT_EQ(scene.materials[0].name, std::string("WinMtl"));
    RT_EXPECT_TRUE(std::abs(scene.materials[0].albedo.g - 0.8f) < 1e-4f);
    RT_EXPECT_TRUE(std::abs(scene.materials[0].roughness - 0.15f) < 1e-4f);

    const Mesh& m = scene.meshes[res.createdMeshes[0]];
    RT_EXPECT_EQ(m.indices.size(), size_t{ 3 });
    RT_EXPECT_EQ(m.indices.size() % 3u, size_t{ 0 });
}
