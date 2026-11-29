// BVHBuilder, PathTracer, AccumulationBuffer & ATrousDenoiser E2E Contract Tests
// Features F12-F15 (built iff RealityTransformerPathTracer + Scene + RHI + Core exist).
// Public headers ONLY.

#include "e2e_gl_helpers.hpp"

#include "core/Logger.h"
#include "core/Window.h"
#include "pathtracer/ATrousDenoiser.h"
#include "pathtracer/AccumulationBuffer.h"
#include "pathtracer/BVHBuilder.h"
#include "pathtracer/GPUStructs.h"
#include "pathtracer/PathTracer.h"
#include "rhi/GLCheck.h"
#include "rhi/Texture2D.h"
#include "scene/BuiltinScenes.h"
#include "scene/Camera.h"
#include "scene/Entity.h"
#include "scene/Material.h"
#include "scene/Mesh.h"
#include "scene/ModelLoader.h"
#include "scene/Scene.h"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace RealityTransformer;

struct CliArgs {
    std::string caseId;
    std::string outDir;
    std::string shadersDir;
    std::string assetsDir;
    std::string fixturesDir;
};

CliArgs ParseArgs(int argc, char** argv) {
    CliArgs args;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--case") {
            args.caseId = argv[++i];
        } else if (key == "--out-dir") {
            args.outDir = argv[++i];
        } else if (key == "--shaders-dir") {
            args.shadersDir = argv[++i];
        } else if (key == "--assets-dir") {
            args.assetsDir = argv[++i];
        } else if (key == "--fixtures-dir") {
            args.fixturesDir = argv[++i];
        }
    }
    return args;
}

fs::path ResolveShadersDir(const CliArgs& args) {
    if (!args.shadersDir.empty()) {
        return fs::path(args.shadersDir);
    }
#ifdef REALITY_SHADERS_DIR
    return fs::path(REALITY_SHADERS_DIR);
#else
    return PathTracer::ResolveDefaultShadersDir();
#endif
}

fs::path ResolveAssetsDir(const CliArgs& args) {
    if (!args.assetsDir.empty()) {
        return fs::path(args.assetsDir);
    }
#ifdef REALITY_ASSETS_DIR
    return fs::path(REALITY_ASSETS_DIR);
#else
    return BuiltinScenes::ResolveDefaultAssetsRoot();
#endif
}

fs::path ResolveFixturesDir(const CliArgs& args) {
    if (!args.fixturesDir.empty()) {
        return fs::path(args.fixturesDir);
    }
#ifdef REALITY_E2E_FIXTURES_DIR
    return fs::path(REALITY_E2E_FIXTURES_DIR);
#else
    return fs::path("tests/e2e/fixtures");
#endif
}

fs::path ResolveOutDir(const CliArgs& args) {
    if (!args.outDir.empty()) {
        fs::path d(args.outDir);
        std::error_code ec;
        fs::create_directories(d, ec);
        return d;
    }
    fs::path d = fs::temp_directory_path() / ("rt_e2e_pt_" + args.caseId);
    std::error_code ec;
    fs::create_directories(d, ec);
    return d;
}

std::optional<Window> CreateHiddenGL46Window(const char* title = "E2E_PathTracer_GL") {
    WindowSpec spec;
    spec.width = 320;
    spec.height = 240;
    spec.title = title;
    spec.visible = false;
    spec.debugContext = true;
    return Window::Create(spec);
}

#define CHECK_TRUE(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n"; \
            return 1; \
        } \
    } while (0)

bool NearFloat(float a, float b, float eps = 1e-4f) {
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= eps;
}

bool NearVec3(const glm::vec3& a, const glm::vec3& b, float eps = 1e-4f) {
    return NearFloat(a.x, b.x, eps) && NearFloat(a.y, b.y, eps) && NearFloat(a.z, b.z, eps);
}

bool ValidateFiniteRGBA(const std::vector<float>& rgba) {
    for (float v : rgba) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

bool WritePFMFromRGBA(
    const fs::path& outPath,
    int width,
    int height,
    const std::vector<float>& rgba,
    bool reinhardTonemap)
{
    if (!ValidateFiniteRGBA(rgba)) {
        return false;
    }
    if (static_cast<size_t>(width) * static_cast<size_t>(height) * 4u != rgba.size()) {
        return false;
    }

    std::ofstream out(outPath, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out << "PF\n" << width << " " << height << "\n-1.0\n";

    std::vector<float> rgb(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);
    const size_t nPix = static_cast<size_t>(width) * static_cast<size_t>(height);
    for (size_t i = 0; i < nPix; ++i) {
        for (size_t c = 0; c < 3u; ++c) {
            float v = rgba[i * 4u + c];
            if (reinhardTonemap) {
                v = std::max(0.0f, v);
                v = v / (1.0f + v);
            }
            rgb[i * 3u + c] = v;
        }
    }
    out.write(reinterpret_cast<const char*>(rgb.data()),
              static_cast<std::streamsize>(rgb.size() * sizeof(float)));
    return out.good();
}

bool ExportTexturePFM(
    const Texture2D& tex,
    const fs::path& outPath,
    bool reinhardTonemap)
{
    const int w = static_cast<int>(tex.GetWidth());
    const int h = static_cast<int>(tex.GetHeight());
    if (w <= 0 || h <= 0) {
        return false;
    }
    const std::vector<float> rgba = E2E::ReadTextureRGBA32F(tex.GetID(), w, h);
    return WritePFMFromRGBA(outPath, w, h, rgba, reinhardTonemap);
}

float ComputeMeanLumaRGBA(const std::vector<float>& rgba) {
    const size_t nPix = rgba.size() / 4u;
    if (nPix == 0u) return 0.0f;
    double sum = 0.0;
    for (size_t i = 0; i < nPix; ++i) {
        const float r = rgba[i * 4u + 0u];
        const float g = rgba[i * 4u + 1u];
        const float b = rgba[i * 4u + 2u];
        sum += 0.2126 * static_cast<double>(r) +
               0.7152 * static_cast<double>(g) +
               0.0722 * static_cast<double>(b);
    }
    return static_cast<float>(sum / static_cast<double>(nPix));
}

float ComputeMAERGBA(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<float>::infinity();
    const size_t nPix = a.size() / 4u;
    double sum = 0.0;
    for (size_t i = 0; i < nPix; ++i) {
        for (size_t c = 0; c < 3u; ++c) {
            sum += std::abs(static_cast<double>(a[i * 4u + c]) - static_cast<double>(b[i * 4u + c]));
        }
    }
    return static_cast<float>(sum / static_cast<double>(nPix * 3u));
}

bool ValidateBVHInvariants(const BVHBuildResult& bvh, std::string& errOut) {
    if (bvh.totalTriangles == 0u) {
        if (!bvh.nodes.empty() || !bvh.triangles.empty() || bvh.nodeCount != 0u || bvh.bvhDepth != 0u) {
            errOut = "Non-empty metadata on zero-triangle BVH";
            return false;
        }
        return true;
    }
    if (bvh.nodes.empty() || bvh.nodeCount != bvh.nodes.size() || bvh.triangles.size() != bvh.totalTriangles) {
        errOut = "BVH vector size mismatch";
        return false;
    }

    std::vector<uint32_t> triCoverage(bvh.totalTriangles, 0u);
    std::vector<uint32_t> stack;
    stack.push_back(0u);
    constexpr float kEps = 1e-4f;

    while (!stack.empty()) {
        const uint32_t nodeIdx = stack.back();
        stack.pop_back();
        if (nodeIdx >= bvh.nodes.size()) {
            errOut = "BVH node index out of range";
            return false;
        }
        const BVHNodeGPU& node = bvh.nodes[nodeIdx];
        const glm::vec3 bmin(node.minLeft);
        const glm::vec3 bmax(node.maxCount);
        for (int a = 0; a < 3; ++a) {
            if (!std::isfinite(bmin[a]) || !std::isfinite(bmax[a]) || bmin[a] > bmax[a] + kEps) {
                errOut = "Invalid or non-finite BVH node AABB";
                return false;
            }
        }

        const uint32_t leftFirst = std::bit_cast<uint32_t>(node.minLeft.w);
        const uint32_t primCount = std::bit_cast<uint32_t>(node.maxCount.w);

        if (primCount > 0u) {
            if (static_cast<uint64_t>(leftFirst) + static_cast<uint64_t>(primCount) > bvh.totalTriangles) {
                errOut = "Leaf primitive range out of bounds";
                return false;
            }
            for (uint32_t i = 0u; i < primCount; ++i) {
                const uint32_t tIdx = leftFirst + i;
                ++triCoverage[tIdx];
                const TriangleGPU& tri = bvh.triangles[tIdx];
                const glm::vec3 verts[3] = {
                    glm::vec3(tri.v0_u0),
                    glm::vec3(tri.v1_v0),
                    glm::vec3(tri.v2_u1)
                };
                for (const glm::vec3& v : verts) {
                    if (v.x < bmin.x - kEps || v.y < bmin.y - kEps || v.z < bmin.z - kEps ||
                        v.x > bmax.x + kEps || v.y > bmax.y + kEps || v.z > bmax.z + kEps) {
                        errOut = "Leaf AABB does not enclose triangle vertex";
                        return false;
                    }
                }
            }
        } else {
            if (static_cast<uint64_t>(leftFirst) + 1u >= bvh.nodes.size()) {
                errOut = "Internal node child indices out of bounds";
                return false;
            }
            for (uint32_t childIdx : { leftFirst, leftFirst + 1u }) {
                const BVHNodeGPU& child = bvh.nodes[childIdx];
                const glm::vec3 cmin(child.minLeft);
                const glm::vec3 cmax(child.maxCount);
                if (cmin.x < bmin.x - kEps || cmin.y < bmin.y - kEps || cmin.z < bmin.z - kEps ||
                    cmax.x > bmax.x + kEps || cmax.y > bmax.y + kEps || cmax.z > bmax.z + kEps) {
                    errOut = "Parent AABB does not enclose child AABB";
                    return false;
                }
                stack.push_back(childIdx);
            }
        }
    }

    for (uint32_t t = 0u; t < bvh.totalTriangles; ++t) {
        if (triCoverage[t] != 1u) {
            errOut = "Triangle coverage count != 1";
            return false;
        }
    }
    return true;
}

Mesh MakeSingleTriangleMesh(
    const glm::vec3& p0,
    const glm::vec3& p1,
    const glm::vec3& p2,
    const glm::vec3& normal)
{
    Mesh m;
    m.name = "Tri";
    m.vertices = {
        Vertex{ p0, normal, glm::vec2(0.0f, 0.0f) },
        Vertex{ p1, normal, glm::vec2(1.0f, 0.0f) },
        Vertex{ p2, normal, glm::vec2(0.0f, 1.0f) }
    };
    m.indices = { 0u, 1u, 2u };
    m.ComputeBounds();
    return m;
}

Mesh MakeQuadMesh(
    const glm::vec3& v0,
    const glm::vec3& v1,
    const glm::vec3& v2,
    const glm::vec3& v3,
    const glm::vec3& normal)
{
    Mesh m;
    m.name = "Quad";
    m.vertices = {
        Vertex{ v0, normal, glm::vec2(0, 0) },
        Vertex{ v1, normal, glm::vec2(1, 0) },
        Vertex{ v2, normal, glm::vec2(1, 1) },
        Vertex{ v3, normal, glm::vec2(0, 1) }
    };
    m.indices = { 0u, 1u, 2u, 0u, 2u, 3u };
    m.ComputeBounds();
    return m;
}

Scene BuildSphereTestBox(const Material& sphereMat) {
    Scene scene;

    Material white;
    white.name = "White";
    white.albedo = glm::vec3(0.75f, 0.75f, 0.75f);
    white.roughness = 0.85f;
    const uint32_t whiteIdx = scene.AddMaterial(white);

    Material red;
    red.name = "Red";
    red.albedo = glm::vec3(0.85f, 0.12f, 0.10f);
    red.roughness = 0.85f;
    const uint32_t redIdx = scene.AddMaterial(red);

    Material blue;
    blue.name = "Blue";
    blue.albedo = glm::vec3(0.12f, 0.25f, 0.85f);
    blue.roughness = 0.85f;
    const uint32_t blueIdx = scene.AddMaterial(blue);

    Material light;
    light.name = "Light";
    light.albedo = glm::vec3(1.0f);
    light.emissionColor = glm::vec3(1.0f, 0.96f, 0.90f);
    light.emissionStrength = 12.0f;
    const uint32_t lightIdx = scene.AddMaterial(light);

    const uint32_t sphereMatIdx = scene.AddMaterial(sphereMat);

    // Room: floor, ceiling, back wall, colored left/right walls, large area light
    const uint32_t floorM = scene.AddMesh(MakeQuadMesh({-1.5f,0,1.5f},{1.5f,0,1.5f},{1.5f,0,-1.5f},{-1.5f,0,-1.5f},{0,1,0}));
    const uint32_t ceilM  = scene.AddMesh(MakeQuadMesh({-1.5f,2, -1.5f},{1.5f,2,-1.5f},{1.5f,2,1.5f},{-1.5f,2,1.5f},{0,-1,0}));
    const uint32_t backM  = scene.AddMesh(MakeQuadMesh({-1.5f,0,-1.5f},{1.5f,0,-1.5f},{1.5f,2,-1.5f},{-1.5f,2,-1.5f},{0,0,1}));
    const uint32_t leftM  = scene.AddMesh(MakeQuadMesh({-1.5f,0,1.5f},{-1.5f,0,-1.5f},{-1.5f,2,-1.5f},{-1.5f,2,1.5f},{1,0,0}));
    const uint32_t rightM = scene.AddMesh(MakeQuadMesh({1.5f,0,-1.5f},{1.5f,0,1.5f},{1.5f,2,1.5f},{1.5f,2,-1.5f},{-1,0,0}));
    const uint32_t lightM = scene.AddMesh(MakeQuadMesh({-0.6f,1.99f,-0.6f},{0.6f,1.99f,-0.6f},{0.6f,1.99f,0.6f},{-0.6f,1.99f,0.6f},{0,-1,0}));
    const uint32_t sphM   = scene.AddMesh(Mesh::CreateUVSphere(0.55f, 24u, 32u, "CenterSphere"));

    scene.CreateEntity("Floor", static_cast<int32_t>(floorM), static_cast<int32_t>(whiteIdx));
    scene.CreateEntity("Ceiling", static_cast<int32_t>(ceilM), static_cast<int32_t>(whiteIdx));
    scene.CreateEntity("Back", static_cast<int32_t>(backM), static_cast<int32_t>(whiteIdx));
    scene.CreateEntity("Left", static_cast<int32_t>(leftM), static_cast<int32_t>(redIdx));
    scene.CreateEntity("Right", static_cast<int32_t>(rightM), static_cast<int32_t>(blueIdx));
    scene.CreateEntity("Light", static_cast<int32_t>(lightM), static_cast<int32_t>(lightIdx));

    const uint32_t sEnt = scene.CreateEntity("Sphere", static_cast<int32_t>(sphM), static_cast<int32_t>(sphereMatIdx));
    scene.entities[sEnt].transform.SetPosition(glm::vec3(0.0f, 0.70f, 0.0f));

    scene.environment.type = EnvironmentType::SolidColor;
    scene.environment.intensity = 0.0f;
    scene.camera.SetPosition(glm::vec3(0.0f, 0.75f, 1.80f));
    scene.camera.SetYawPitch(-90.0f, 0.0f);
    scene.camera.SetFovDegrees(45.0f);
    scene.camera.SetNearFar(0.05f, 50.0f);
    scene.UpdateTransforms();
    return scene;
}

// ============================================================================
// F12 — CPU SAH-Binned Binary BVH Builder
// ============================================================================

int Run_F12_T1_01() {
    Scene scene;
    CHECK_TRUE(BuiltinScenes::LoadCornellBox(scene), "LoadCornellBox failed");
    const BVHBuildResult bvh = BVHBuilder::Build(scene);

    CHECK_TRUE(bvh.totalTriangles > 0u, "totalTriangles == 0");
    CHECK_TRUE(bvh.nodeCount >= 1u && bvh.nodes.size() == bvh.nodeCount, "Invalid nodeCount");
    CHECK_TRUE(bvh.bvhDepth >= 1u, "Invalid bvhDepth");
    CHECK_TRUE(bvh.lights.size() == 2u, "Expected 2 area light triangles for Cornell CeilingLight");
    CHECK_TRUE(bvh.skippedEntities == 0u, "Unexpected skippedEntities on Cornell Box");
    CHECK_TRUE(bvh.skippedDegenerateTriangles == 0u, "Unexpected skippedDegenerateTriangles on Cornell Box");
    return 0;
}

int Run_F12_T1_02(const CliArgs& args) {
    Scene cornell;
    CHECK_TRUE(BuiltinScenes::LoadCornellBox(cornell), "LoadCornellBox failed");
    const BVHBuildResult bvhC = BVHBuilder::Build(cornell);
    std::string err;
    CHECK_TRUE(ValidateBVHInvariants(bvhC, err), "Cornell BVH invariant failed: " + err);

    Scene pbr;
    CHECK_TRUE(BuiltinScenes::LoadPBRShowcase(pbr, ResolveAssetsDir(args)), "LoadPBRShowcase failed");
    const BVHBuildResult bvhP = BVHBuilder::Build(pbr);
    CHECK_TRUE(ValidateBVHInvariants(bvhP, err), "PBR Showcase BVH invariant failed: " + err);
    return 0;
}

int Run_F12_T1_03() {
    // 1. Hierarchical parent+child transform flattening
    {
        Scene s;
        Material mat;
        const uint32_t matIdx = s.AddMaterial(mat);
        const uint32_t meshIdx = s.AddMesh(MakeSingleTriangleMesh(
            glm::vec3(0.0f, 0.0f, 0.0f),
            glm::vec3(1.0f, 0.0f, 0.0f),
            glm::vec3(0.0f, 1.0f, 0.0f),
            glm::vec3(0.0f, 0.0f, 1.0f)));

        const uint32_t p = s.CreateEntity("Parent");
        s.entities[p].transform.SetPosition(glm::vec3(10.0f, 0.0f, 0.0f));
        s.entities[p].transform.SetEulerDegrees(glm::vec3(0.0f, 90.0f, 0.0f));

        const uint32_t c = s.CreateEntity("Child", static_cast<int32_t>(meshIdx), static_cast<int32_t>(matIdx));
        s.entities[c].transform.SetPosition(glm::vec3(0.0f, 2.0f, 0.0f));
        s.entities[c].transform.SetScale(glm::vec3(2.0f, 1.0f, 1.0f));
        CHECK_TRUE(s.SetEntityParent(c, static_cast<int32_t>(p)), "SetEntityParent failed");

        const BVHBuildResult bvh = BVHBuilder::Build(s);
        CHECK_TRUE(bvh.totalTriangles == 1u, "Expected 1 triangle");
        const glm::mat4 world = s.entities[c].transform.GetWorldMatrix();
        const glm::vec3 exp0 = glm::vec3(world * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
        const glm::vec3 exp1 = glm::vec3(world * glm::vec4(1.0f, 0.0f, 0.0f, 1.0f));
        const glm::vec3 exp2 = glm::vec3(world * glm::vec4(0.0f, 1.0f, 0.0f, 1.0f));
        const glm::vec3 expN = glm::normalize(s.entities[c].transform.GetNormalMatrix() * glm::vec3(0, 0, 1));

        CHECK_TRUE(NearVec3(glm::vec3(bvh.triangles[0].v0_u0), exp0, 1e-4f), "Flattened v0 mismatch");
        CHECK_TRUE(NearVec3(glm::vec3(bvh.triangles[0].v1_v0), exp1, 1e-4f), "Flattened v1 mismatch");
        CHECK_TRUE(NearVec3(glm::vec3(bvh.triangles[0].v2_u1), exp2, 1e-4f), "Flattened v2 mismatch");
        CHECK_TRUE(NearVec3(glm::vec3(bvh.triangles[0].n0_v1), expN, 1e-4f), "Flattened n0 mismatch");
    }

    // 2. Negative-scale winding flip
    {
        Scene s;
        const uint32_t matIdx = s.AddMaterial(Material{});
        const uint32_t meshIdx = s.AddMesh(MakeSingleTriangleMesh(
            glm::vec3(0.0f, 0.0f, 0.0f),
            glm::vec3(1.0f, 0.0f, 0.0f),
            glm::vec3(0.0f, 1.0f, 0.0f),
            glm::vec3(0.0f, 0.0f, 1.0f)));
        const uint32_t ent = s.CreateEntity("Mirrored", static_cast<int32_t>(meshIdx), static_cast<int32_t>(matIdx));
        s.entities[ent].transform.SetScale(glm::vec3(-1.0f, 1.0f, 1.0f));

        const BVHBuildResult bvh = BVHBuilder::Build(s);
        CHECK_TRUE(bvh.totalTriangles == 1u, "Mirrored triangle missing");
        const glm::vec3 p0(bvh.triangles[0].v0_u0);
        const glm::vec3 p1(bvh.triangles[0].v1_v0);
        const glm::vec3 p2(bvh.triangles[0].v2_u1);
        // Original cross((1,0,0), (0,1,0)) = +Z; mirrored X flips to -X,0,0 & 0,1,0 -> swapped p1/p2 gives +Z!
        const glm::vec3 geomN = glm::normalize(glm::cross(p1 - p0, p2 - p0));
        CHECK_TRUE(geomN.z > 0.99f, "Negative-scale winding was not flipped cleanly");
    }
    return 0;
}

int Run_F12_T1_04() {
    Scene scene;
    CHECK_TRUE(BuiltinScenes::LoadCornellBox(scene), "LoadCornellBox failed");
    const BVHBuildResult bvh = BVHBuilder::Build(scene);
    CHECK_TRUE(!bvh.lights.empty(), "Expected emissive lights");

    double pdfSum = 0.0;
    uint32_t emissiveTriCount = 0u;
    for (uint32_t lIdx = 0u; lIdx < static_cast<uint32_t>(bvh.lights.size()); ++lIdx) {
        const LightGPU& l = bvh.lights[lIdx];
        CHECK_TRUE(l.v0_area.w > 0.0f && std::isfinite(l.v0_area.w), "Light area invalid");
        const uint32_t triIdx = std::bit_cast<uint32_t>(l.edge2_pad.w);
        CHECK_TRUE(triIdx < bvh.totalTriangles, "Light triangleIndex out of range");
        CHECK_TRUE(bvh.triangles[triIdx].meta.z == lIdx, "Triangle lightID mismatch");
        pdfSum += static_cast<double>(l.emission_pdf.w);
    }
    CHECK_TRUE(NearFloat(static_cast<float>(pdfSum), 1.0f, 1e-4f), "Sum of light selectionPdf != 1");

    for (const TriangleGPU& tri : bvh.triangles) {
        const Material& m = scene.materials[tri.meta.x];
        if (m.IsEmissive()) {
            ++emissiveTriCount;
            CHECK_TRUE(tri.meta.z < bvh.lights.size(), "Emissive tri missing valid lightID");
        } else {
            CHECK_TRUE(tri.meta.z == kInvalidGPUIindex, "Non-emissive tri has non-invalid lightID");
        }
    }
    CHECK_TRUE(emissiveTriCount == bvh.lights.size(), "Emissive tri count != light count");
    return 0;
}

int Run_F12_T1_05(const CliArgs& args) {
    Scene pbr;
    CHECK_TRUE(BuiltinScenes::LoadPBRShowcase(pbr, ResolveAssetsDir(args)), "LoadPBRShowcase failed");
    const BVHBuildResult bvh = BVHBuilder::Build(pbr);

    CHECK_TRUE(bvh.totalTriangles > 1000u, "Expected > 1000 triangles in PBR Showcase");
    CHECK_TRUE(bvh.nodeCount <= 2u * bvh.totalTriangles, "nodeCount exceeded 2*N");
    CHECK_TRUE(bvh.bvhDepth > 2u && bvh.bvhDepth <= 64u, "bvhDepth outside (2, 64]");
    CHECK_TRUE(bvh.lights.size() >= 2u, "Expected >= 2 area lights in PBR Showcase");
    return 0;
}

int Run_F12_T2_01() {
    Scene empty;
    const BVHBuildResult bvh = BVHBuilder::Build(empty);
    CHECK_TRUE(bvh.totalTriangles == 0u && bvh.nodeCount == 0u && bvh.bvhDepth == 0u &&
               bvh.lights.empty() && bvh.nodes.empty() && bvh.triangles.empty(),
               "Empty scene BVH did not return clean zero state");
    return 0;
}

int Run_F12_T2_02(const CliArgs& args) {
    const fs::path objPath = ResolveFixturesDir(args) / "obj" / "degenerate_collinear.obj";
    CHECK_TRUE(fs::exists(objPath), "Missing fixture obj/degenerate_collinear.obj");

    Scene scene;
    const auto loadRes = ModelLoader::LoadObj(scene, objPath);
    CHECK_TRUE(loadRes.success, "LoadObj degenerate_collinear.obj failed: " + loadRes.error);

    const BVHBuildResult bvh = BVHBuilder::Build(scene);
    CHECK_TRUE(bvh.totalTriangles == 2u, "Expected 2 valid triangles");
    CHECK_TRUE(bvh.skippedDegenerateTriangles == 4u, "Expected 4 skipped degenerate triangles");

    std::string err;
    CHECK_TRUE(ValidateBVHInvariants(bvh, err), "Degenerate-filtered BVH invariant failed: " + err);
    return 0;
}

int Run_F12_T2_03() {
    Scene scene;
    const uint32_t matIdx = scene.AddMaterial(Material{});
    const uint32_t meshIdx = scene.AddMesh(MakeSingleTriangleMesh(
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}));

    const uint32_t hidden = scene.CreateEntity("Hidden", static_cast<int32_t>(meshIdx), static_cast<int32_t>(matIdx));
    scene.entities[hidden].visible = false;

    scene.CreateEntity("OOBMesh", 99, static_cast<int32_t>(matIdx));
    scene.CreateEntity("OOBMat", static_cast<int32_t>(meshIdx), 99);

    const uint32_t singular = scene.CreateEntity("ZeroScale", static_cast<int32_t>(meshIdx), static_cast<int32_t>(matIdx));
    scene.entities[singular].transform.SetScale(0.0f);

    scene.CreateEntity("ValidTri", static_cast<int32_t>(meshIdx), static_cast<int32_t>(matIdx));

    const BVHBuildResult bvh = BVHBuilder::Build(scene);
    CHECK_TRUE(bvh.totalTriangles == 1u, "Expected exactly 1 valid triangle");
    CHECK_TRUE(bvh.skippedEntities == 3u, "Expected 3 skipped invalid/singular entities");
    std::string err;
    CHECK_TRUE(ValidateBVHInvariants(bvh, err), "Filtered BVH invariant failed: " + err);
    return 0;
}

int Run_F12_T2_04() {
    Scene scene;
    const uint32_t matIdx = scene.AddMaterial(Material{});
    Mesh m;
    m.name = "Coincident";
    for (int i = 0; i < 16; ++i) {
        const float angle = static_cast<float>(i) * 0.2f;
        const glm::vec3 v0(std::cos(angle), std::sin(angle), 0.0f);
        const glm::vec3 v1 = -v0 * 0.5f + glm::vec3(0.0f, 0.0f, 0.5f);
        const glm::vec3 v2 = -v0 * 0.5f + glm::vec3(0.0f, 0.0f, -0.5f);
        // All triangles share exact centroid (0, 0, 0)
        const uint32_t base = static_cast<uint32_t>(m.vertices.size());
        const glm::vec3 n = glm::normalize(glm::cross(v1 - v0, v2 - v0));
        m.vertices.push_back({ v0, n, {0, 0} });
        m.vertices.push_back({ v1, n, {1, 0} });
        m.vertices.push_back({ v2, n, {0, 1} });
        m.indices.push_back(base + 0u);
        m.indices.push_back(base + 1u);
        m.indices.push_back(base + 2u);
    }
    m.ComputeBounds();
    const uint32_t meshIdx = scene.AddMesh(std::move(m));
    scene.CreateEntity("CoincidentEnt", static_cast<int32_t>(meshIdx), static_cast<int32_t>(matIdx));

    const BVHBuildResult bvh = BVHBuilder::Build(scene);
    CHECK_TRUE(bvh.totalTriangles == 16u && bvh.bvhDepth <= 64u, "Coincident centroid build failed");
    std::string err;
    CHECK_TRUE(ValidateBVHInvariants(bvh, err), "Coincident centroid BVH invariant failed: " + err);
    return 0;
}

int Run_F12_T2_05() {
    Scene scene;
    const uint32_t matIdx = scene.AddMaterial(Material{});
    const uint32_t meshIdx = scene.AddMesh(Mesh::CreateUVSphere(1.0f, 16u, 24u));
    scene.CreateEntity("Sphere", static_cast<int32_t>(meshIdx), static_cast<int32_t>(matIdx));

    BVHBuildSettings s1;
    s1.sahBins = 1u;
    const BVHBuildResult r1 = BVHBuilder::Build(scene, s1);
    std::string err;
    CHECK_TRUE(ValidateBVHInvariants(r1, err), "sahBins=1 failed: " + err);

    BVHBuildSettings s2;
    s2.sahBins = 128u;
    const BVHBuildResult r2 = BVHBuilder::Build(scene, s2);
    CHECK_TRUE(ValidateBVHInvariants(r2, err), "sahBins=128 failed: " + err);

    BVHBuildSettings s3;
    s3.maxDepth = 4u;
    const BVHBuildResult r3 = BVHBuilder::Build(scene, s3);
    CHECK_TRUE(r3.bvhDepth <= 4u, "bvhDepth exceeded maxDepth=4");
    CHECK_TRUE(ValidateBVHInvariants(r3, err), "maxDepth=4 failed: " + err);
    return 0;
}

// ============================================================================
// F13 — GPU Compute Path Tracer Kernel
// ============================================================================

int Run_F13_T1_01(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F13_T1_01");
    CHECK_TRUE(win.has_value() && GLAD_GL_VERSION_4_6, "GL 4.6 context failed");

    const fs::path shadersDir = ResolveShadersDir(args);
    const fs::path outDir = ResolveOutDir(args);

    auto pt = PathTracer::Create(128u, 128u, shadersDir);
    CHECK_TRUE(pt.has_value() && pt->IsValid(), "PathTracer::Create failed");

    Scene cornell;
    CHECK_TRUE(BuiltinScenes::LoadCornellBox(cornell), "LoadCornellBox failed");
    cornell.camera.SetViewportSize(128u, 128u);
    pt->SyncScene(cornell);

    PathTracerSettings cfg;
    cfg.maxBounces = 8u;
    cfg.samplesPerFrame = 1u;
    cfg.enableDenoiser = false;
    for (int f = 0; f < 8; ++f) {
        pt->Render(cornell.camera, cfg);
    }

    CHECK_TRUE(ExportTexturePFM(pt->GetHDRTexture(), outDir / "cornell_hdr.pfm", true),
               "Failed exporting cornell_hdr.pfm");
    CHECK_TRUE(ExportTexturePFM(pt->GetAlbedoGBuffer(), outDir / "cornell_albedo.pfm", false),
               "Failed exporting cornell_albedo.pfm");
    CHECK_TRUE(ExportTexturePFM(pt->GetNormalGBuffer(), outDir / "cornell_normal.pfm", false),
               "Failed exporting cornell_normal.pfm");

    const std::vector<float> heat = E2E::ReadTextureRGBA32F(pt->GetHeatmapTexture().GetID(), 128, 128);
    CHECK_TRUE(ValidateFiniteRGBA(heat), "Non-finite heatmap values");
    bool hasPositiveHeat = false;
    for (size_t i = 0; i < heat.size(); i += 4u) {
        if (heat[i] > 0.0f) {
            hasPositiveHeat = true;
            break;
        }
    }
    CHECK_TRUE(hasPositiveHeat, "Heatmap texture is all zero");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F13_T1_01"), "Dirty GL state");
    return 0;
}

int Run_F13_T1_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F13_T1_02");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path outDir = ResolveOutDir(args);
    auto pt = PathTracer::Create(128u, 128u, ResolveShadersDir(args));
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(128u, 128u);
    pt->SyncScene(cornell);

    PathTracerSettings cfg;
    cfg.samplesPerFrame = 1u;
    cfg.enableDenoiser = false;
    pt->Render(cornell.camera, cfg);

    const std::vector<float> albedo = E2E::ReadTextureRGBA32F(pt->GetAlbedoGBuffer().GetID(), 128, 128);
    const std::vector<float> normal = E2E::ReadTextureRGBA32F(pt->GetNormalGBuffer().GetID(), 128, 128);
    const std::vector<float> heat = E2E::ReadTextureRGBA32F(pt->GetHeatmapTexture().GetID(), 128, 128);

    CHECK_TRUE(ValidateFiniteRGBA(albedo) && ValidateFiniteRGBA(normal) && ValidateFiniteRGBA(heat),
               "Non-finite G-buffers");

    int redWallHits = 0;
    int greenWallHits = 0;
    int validNormalHits = 0;
    for (int y = 40; y < 88; ++y) {
        for (int x = 0; x < 128; ++x) {
            const size_t idx = (static_cast<size_t>(y) * 128u + static_cast<size_t>(x)) * 4u;
            if (normal[idx + 3u] > 0.5f) {
                const float nLen = glm::length(glm::vec3(normal[idx], normal[idx + 1u], normal[idx + 2u]));
                CHECK_TRUE(NearFloat(nLen, 1.0f, 0.05f), "Non-unit G-buffer normal");
                CHECK_TRUE(heat[idx] > 0.0f, "Hit pixel has zero BVH heatmap cost");
                ++validNormalHits;
            }
            if (x >= 4 && x <= 14 && albedo[idx] > albedo[idx + 1u] * 2.0f && albedo[idx] > albedo[idx + 2u] * 2.0f) {
                ++redWallHits;
            }
            if (x >= 113 && x <= 123 && albedo[idx + 1u] > albedo[idx] * 2.0f && albedo[idx + 1u] > albedo[idx + 2u] * 2.0f) {
                ++greenWallHits;
            }
        }
    }

    CHECK_TRUE(validNormalHits > 1000, "Too few valid normal hits");
    CHECK_TRUE(redWallHits > 50, "Left wall red albedo not detected in primary G-buffer");
    CHECK_TRUE(greenWallHits > 50, "Right wall green albedo not detected in primary G-buffer");

    CHECK_TRUE(WritePFMFromRGBA(outDir / "albedo.pfm", 128, 128, albedo, false), "Write albedo.pfm failed");
    CHECK_TRUE(WritePFMFromRGBA(outDir / "normal.pfm", 128, 128, normal, false), "Write normal.pfm failed");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F13_T1_02"), "Dirty GL state");
    return 0;
}

int Run_F13_T1_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F13_T1_03");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path shadersDir = ResolveShadersDir(args);
    const fs::path outDir = ResolveOutDir(args);

    Material mMatte;
    mMatte.albedo = glm::vec3(0.8f, 0.2f, 0.2f);
    mMatte.roughness = 0.90f;

    Material mMirror;
    mMirror.albedo = glm::vec3(0.95f, 0.95f, 0.96f);
    mMirror.roughness = 0.01f;
    mMirror.metallic = 1.0f;

    Material mGlass;
    mGlass.albedo = glm::vec3(0.98f, 0.99f, 1.0f);
    mGlass.roughness = 0.01f;
    mGlass.ior = 1.5f;
    mGlass.transmission = 1.0f;

    Material mRough;
    mRough.albedo = glm::vec3(0.25f, 0.55f, 0.85f);
    mRough.roughness = 0.45f;

    struct Variant {
        const char* filename;
        Material mat;
    };
    const Variant variants[4] = {
        { "matte.pfm", mMatte },
        { "mirror.pfm", mMirror },
        { "glass.pfm", mGlass },
        { "rough_ggx.pfm", mRough },
    };

    for (const auto& v : variants) {
        auto pt = PathTracer::Create(64u, 64u, shadersDir);
        CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");
        Scene scene = BuildSphereTestBox(v.mat);
        scene.camera.SetViewportSize(64u, 64u);
        pt->SyncScene(scene);
        PathTracerSettings cfg;
        cfg.maxBounces = 6u;
        cfg.samplesPerFrame = 2u;
        cfg.enableDenoiser = false;
        for (int f = 0; f < 4; ++f) {
            pt->Render(scene.camera, cfg);
        }
        CHECK_TRUE(ExportTexturePFM(pt->GetHDRTexture(), outDir / v.filename, true),
                   std::string("Export failed: ") + v.filename);
    }

    CHECK_TRUE(GLCheck::VerifyCleanGLState("F13_T1_03"), "Dirty GL state");
    return 0;
}

int Run_F13_T1_04(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F13_T1_04");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path outDir = ResolveOutDir(args);
    auto pt = PathTracer::Create(128u, 128u, ResolveShadersDir(args));
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene pbr;
    CHECK_TRUE(BuiltinScenes::LoadPBRShowcase(pbr, ResolveAssetsDir(args)), "LoadPBRShowcase failed");
    pbr.camera.SetViewportSize(128u, 128u);
    pt->SyncScene(pbr);

    PathTracerSettings cfg;
    cfg.maxBounces = 6u;
    cfg.samplesPerFrame = 1u;
    cfg.enableDenoiser = false;
    for (int f = 0; f < 4; ++f) {
        pt->Render(pbr.camera, cfg);
    }

    CHECK_TRUE(ExportTexturePFM(pt->GetHDRTexture(), outDir / "pbr_showcase.pfm", true),
               "Export pbr_showcase.pfm failed");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F13_T1_04"), "Dirty GL state");
    return 0;
}

int Run_F13_T1_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F13_T1_05");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path shadersDir = ResolveShadersDir(args);
    const fs::path outDir = ResolveOutDir(args);
    auto pt = PathTracer::Create(64u, 64u, shadersDir);
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(64u, 64u);
    pt->SyncScene(cornell);

    std::vector<float> rgbaB1;
    std::vector<float> rgbaB8;

    const uint32_t bounceOpts[3] = { 1u, 8u, 16u };
    const uint32_t sppOpts[3] = { 1u, 4u, 8u };
    for (uint32_t b : bounceOpts) {
        for (bool oren : { true, false }) {
            PathTracerSettings cfg;
            cfg.maxBounces = b;
            cfg.samplesPerFrame = (b == 16u) ? 1u : 4u;
            cfg.enableOrenNayar = oren;
            cfg.enableDenoiser = false;
            for (int f = 0; f < 4; ++f) {
                pt->Render(cornell.camera, cfg);
            }
            const std::vector<float> pix = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), 64, 64);
            CHECK_TRUE(ValidateFiniteRGBA(pix), "Non-finite output in nominal sweep");
            if (b == 1u && oren) rgbaB1 = pix;
            if (b == 8u && oren) rgbaB8 = pix;
        }
    }
    for (uint32_t spp : sppOpts) {
        PathTracerSettings cfg;
        cfg.maxBounces = 4u;
        cfg.samplesPerFrame = spp;
        cfg.enableDenoiser = false;
        pt->Render(cornell.camera, cfg);
        CHECK_TRUE(pt->GetAccumulatedSamples() == spp, "SPF sweep sample count mismatch");
    }

    const float meanB1 = ComputeMeanLumaRGBA(rgbaB1);
    const float meanB8 = ComputeMeanLumaRGBA(rgbaB8);
    CHECK_TRUE(meanB8 > meanB1 + 0.01f, "Expected 8-bounce indirect illumination brighter than 1-bounce");
    CHECK_TRUE(WritePFMFromRGBA(outDir / "bounces_1.pfm", 64, 64, rgbaB1, true), "Write bounces_1.pfm failed");
    CHECK_TRUE(WritePFMFromRGBA(outDir / "bounces_8.pfm", 64, 64, rgbaB8, true), "Write bounces_8.pfm failed");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F13_T1_05"), "Dirty GL state");
    return 0;
}

int Run_F13_T2_01(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F13_T2_01");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path shadersDir = ResolveShadersDir(args);
    const fs::path outDir = ResolveOutDir(args);

    auto renderWithBounces = [&](uint32_t bounces, const char* filename) -> bool {
        auto pt = PathTracer::Create(64u, 64u, shadersDir);
        if (!pt) return false;
        Scene cornell;
        BuiltinScenes::LoadCornellBox(cornell);
        cornell.camera.SetViewportSize(64u, 64u);
        pt->SyncScene(cornell);
        PathTracerSettings cfg;
        cfg.maxBounces = bounces;
        cfg.samplesPerFrame = 2u;
        cfg.enableDenoiser = false;
        pt->Render(cornell.camera, cfg);
        pt->Render(cornell.camera, cfg);
        return ExportTexturePFM(pt->GetHDRTexture(), outDir / filename, false);
    };

    CHECK_TRUE(renderWithBounces(0u, "b0.pfm"), "Render bounces=0 failed");
    CHECK_TRUE(renderWithBounces(1u, "b1.pfm"), "Render bounces=1 failed");
    CHECK_TRUE(renderWithBounces(17u, "b17.pfm"), "Render bounces=17 failed");
    CHECK_TRUE(renderWithBounces(16u, "b16.pfm"), "Render bounces=16 failed");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F13_T2_01"), "Dirty GL state");
    return 0;
}

int Run_F13_T2_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F13_T2_02");
    CHECK_TRUE(win.has_value(), "GL context failed");

    auto pt = PathTracer::Create(64u, 64u, ResolveShadersDir(args));
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(64u, 64u);
    pt->SyncScene(cornell);

    PathTracerSettings cfg;
    cfg.samplesPerFrame = 0u; // clamps to 1
    cfg.enableDenoiser = false;
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 1u, "SPF=0 should clamp to 1");

    cfg.samplesPerFrame = 9u; // clamps to 8 (and triggers settings reset)
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 8u, "SPF=9 should clamp to 8");

    const std::vector<float> pix = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), 64, 64);
    CHECK_TRUE(ValidateFiniteRGBA(pix), "Non-finite output on clamped SPF");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F13_T2_02"), "Dirty GL state");
    return 0;
}

int Run_F13_T2_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F13_T2_03");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path shadersDir = ResolveShadersDir(args);
    const fs::path outDir = ResolveOutDir(args);

    auto renderNEE = [&](bool enableNEE, const char* filename) -> bool {
        auto pt = PathTracer::Create(96u, 96u, shadersDir);
        if (!pt) return false;
        Scene cornell;
        BuiltinScenes::LoadCornellBox(cornell);
        cornell.camera.SetViewportSize(96u, 96u);
        pt->SyncScene(cornell);
        PathTracerSettings cfg;
        cfg.maxBounces = 6u;
        cfg.samplesPerFrame = 1u;
        cfg.enableNEE = enableNEE;
        cfg.enableDenoiser = false;
        for (int f = 0; f < 4; ++f) {
            pt->Render(cornell.camera, cfg);
        }
        return ExportTexturePFM(pt->GetHDRTexture(), outDir / filename, true);
    };

    CHECK_TRUE(renderNEE(true, "nee_on.pfm"), "NEE=true render failed");
    CHECK_TRUE(renderNEE(false, "nee_off.pfm"), "NEE=false render failed");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F13_T2_03"), "Dirty GL state");
    return 0;
}

int Run_F13_T2_04(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F13_T2_04");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path shadersDir = ResolveShadersDir(args);
    const fs::path outDir = ResolveOutDir(args);

    for (bool rr : { true, false }) {
        auto pt = PathTracer::Create(64u, 64u, shadersDir);
        CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");
        Scene cornell;
        BuiltinScenes::LoadCornellBox(cornell);
        cornell.camera.SetViewportSize(64u, 64u);
        pt->SyncScene(cornell);
        PathTracerSettings cfg;
        cfg.maxBounces = 12u;
        cfg.samplesPerFrame = 2u;
        cfg.enableRR = rr;
        cfg.enableDenoiser = false;
        for (int f = 0; f < 4; ++f) {
            pt->Render(cornell.camera, cfg);
        }
        CHECK_TRUE(ExportTexturePFM(pt->GetHDRTexture(), outDir / (rr ? "rr_on.pfm" : "rr_off.pfm"), true),
                   "Export RR PFM failed");
    }
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F13_T2_04"), "Dirty GL state");
    return 0;
}

int Run_F13_T2_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F13_T2_05");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path shadersDir = ResolveShadersDir(args);
    const fs::path outDir = ResolveOutDir(args);

    Material clearGlass;
    clearGlass.albedo = glm::vec3(0.98f, 0.99f, 1.0f);
    clearGlass.roughness = 0.01f;
    clearGlass.ior = 1.5f;
    clearGlass.transmission = 1.0f;
    clearGlass.absorptionDensity = 0.0f;

    Material tintedGlass = clearGlass;
    tintedGlass.albedo = glm::vec3(0.20f, 0.92f, 0.20f);
    tintedGlass.absorptionDensity = 3.0f;

    Material ior1Glass = clearGlass;
    ior1Glass.ior = 1.0f;

    auto renderGlass = [&](const Material& mat, const char* filename, std::vector<float>& outRgba) -> bool {
        auto pt = PathTracer::Create(64u, 64u, shadersDir);
        if (!pt) return false;
        Scene scene = BuildSphereTestBox(mat);
        scene.camera.SetViewportSize(64u, 64u);
        pt->SyncScene(scene);
        PathTracerSettings cfg;
        cfg.maxBounces = 8u;
        cfg.samplesPerFrame = 4u;
        cfg.enableDenoiser = false;
        for (int f = 0; f < 3; ++f) {
            pt->Render(scene.camera, cfg);
        }
        outRgba = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), 64, 64);
        return WritePFMFromRGBA(outDir / filename, 64, 64, outRgba, true);
    };

    std::vector<float> clearPix, tintedPix, ior1Pix;
    CHECK_TRUE(renderGlass(clearGlass, "clear_glass.pfm", clearPix), "Clear glass render failed");
    CHECK_TRUE(renderGlass(tintedGlass, "tinted_glass.pfm", tintedPix), "Tinted glass render failed");
    CHECK_TRUE(renderGlass(ior1Glass, "ior1_glass.pfm", ior1Pix), "IOR 1.0 glass render failed");

    // Verify Beer-Lambert absorption in central sphere region (x,y in [24..40))
    double clearLuma = 0.0, tintedLuma = 0.0;
    double clearGreenRatio = 0.0, tintedGreenRatio = 0.0;
    int cnt = 0;
    for (int y = 24; y < 40; ++y) {
        for (int x = 24; x < 40; ++x) {
            const size_t idx = (static_cast<size_t>(y) * 64u + static_cast<size_t>(x)) * 4u;
            clearLuma += 0.2126 * clearPix[idx] + 0.7152 * clearPix[idx + 1u] + 0.0722 * clearPix[idx + 2u];
            tintedLuma += 0.2126 * tintedPix[idx] + 0.7152 * tintedPix[idx + 1u] + 0.0722 * tintedPix[idx + 2u];
            clearGreenRatio += clearPix[idx + 1u] / std::max(clearPix[idx] + clearPix[idx + 2u], 1e-4f);
            tintedGreenRatio += tintedPix[idx + 1u] / std::max(tintedPix[idx] + tintedPix[idx + 2u], 1e-4f);
            ++cnt;
        }
    }
    CHECK_TRUE(tintedLuma < clearLuma, "Beer-Lambert tinted glass should have lower center luminance");
    CHECK_TRUE(tintedGreenRatio / cnt > clearGreenRatio / cnt,
               "Beer-Lambert green tinted glass should have higher G/(R+B) ratio");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F13_T2_05"), "Dirty GL state");
    return 0;
}

int Run_F13_T2_06(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F13_T2_06");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path shadersDir = ResolveShadersDir(args);
    CHECK_TRUE(!PathTracer::Create(0u, 64u, shadersDir).has_value(), "Create(0,64) must return nullopt");
    CHECK_TRUE(!PathTracer::Create(64u, 0u, shadersDir).has_value(), "Create(64,0) must return nullopt");
    CHECK_TRUE(!PathTracer::Create(64u, 64u, "/nonexistent/shaders_xyz_999").has_value(),
               "Create with invalid shadersDir must return nullopt");

    auto pt = PathTracer::Create(64u, 64u, shadersDir);
    CHECK_TRUE(pt.has_value(), "Valid PathTracer::Create failed");

    Scene empty;
    empty.environment.type = EnvironmentType::ProceduralSky;
    empty.environment.intensity = 1.0f;
    empty.camera.SetViewportSize(64u, 64u);
    pt->SyncScene(empty);
    CHECK_TRUE(pt->GetTotalTriangles() == 0u && pt->GetBVHNodeCount() == 0u, "Empty scene triangle/node count != 0");

    PathTracerSettings cfg;
    cfg.enableDenoiser = false;
    pt->Render(empty.camera, cfg);

    const std::vector<float> hdr = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), 64, 64);
    const std::vector<float> normal = E2E::ReadTextureRGBA32F(pt->GetNormalGBuffer().GetID(), 64, 64);
    CHECK_TRUE(ValidateFiniteRGBA(hdr) && ValidateFiniteRGBA(normal), "Non-finite output on empty scene");
    for (size_t i = 0; i < normal.size(); i += 4u) {
        CHECK_TRUE(NearFloat(normal[i + 3u], 0.0f, 1e-5f), "Empty scene normal.w must be 0.0 (sky)");
    }
    CHECK_TRUE(ComputeMeanLumaRGBA(hdr) > 0.05f, "Empty scene sky should be non-black");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F13_T2_06"), "Dirty GL state");
    return 0;
}

// ============================================================================
// F14 — Progressive RGBA32F Accumulation
// ============================================================================

int Run_F14_T1_01(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F14_T1_01");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path outDir = ResolveOutDir(args);
    auto pt = PathTracer::Create(128u, 128u, ResolveShadersDir(args));
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(128u, 128u);
    pt->SyncScene(cornell);

    PathTracerSettings cfg;
    cfg.maxBounces = 8u;
    cfg.samplesPerFrame = 2u;
    cfg.enableDenoiser = false;

    // 2 spp
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 2u, "Expected 2 spp");
    CHECK_TRUE(ExportTexturePFM(pt->GetHDRTexture(), outDir / "low_spp.pfm", true), "Export low_spp.pfm failed");

    // Continue to 48 spp without changing settings
    for (int f = 1; f < 24; ++f) {
        pt->Render(cornell.camera, cfg);
    }
    CHECK_TRUE(pt->GetAccumulatedSamples() == 48u, "Expected 48 spp");
    CHECK_TRUE(ExportTexturePFM(pt->GetHDRTexture(), outDir / "high_spp.pfm", true), "Export high_spp.pfm failed");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F14_T1_01"), "Dirty GL state");
    return 0;
}

int Run_F14_T1_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F14_T1_02");
    CHECK_TRUE(win.has_value(), "GL context failed");

    auto pt = PathTracer::Create(64u, 64u, ResolveShadersDir(args));
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(64u, 64u);
    pt->SyncScene(cornell);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 0u, "Initial samples must be 0");

    PathTracerSettings cfg;
    cfg.samplesPerFrame = 1u;
    cfg.enableDenoiser = false;

    std::vector<float> prevPix;
    float delta12 = 0.0f;
    float delta910 = 0.0f;

    for (uint32_t f = 1u; f <= 10u; ++f) {
        pt->Render(cornell.camera, cfg);
        CHECK_TRUE(pt->GetAccumulatedSamples() == f, "Sample counter did not advance linearly");
        const std::vector<float> curPix = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), 64, 64);
        CHECK_TRUE(ValidateFiniteRGBA(curPix), "Non-finite pixel");
        if (f == 2u) delta12 = ComputeMAERGBA(prevPix, curPix);
        if (f == 10u) delta910 = ComputeMAERGBA(prevPix, curPix);
        prevPix = curPix;
    }
    CHECK_TRUE(delta910 < delta12, "Expected smaller frame-to-frame delta at 10 spp vs 2 spp");

    cfg.samplesPerFrame = 4u;
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 4u, "Expected reset to 4 on SPF change");
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 8u, "Expected 8 after second SPF=4 frame");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F14_T1_02"), "Dirty GL state");
    return 0;
}

int Run_F14_T1_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F14_T1_03");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path outDir = ResolveOutDir(args);
    auto pt = PathTracer::Create(64u, 64u, ResolveShadersDir(args));
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(64u, 64u);
    pt->SyncScene(cornell);

    PathTracerSettings cfg;
    cfg.samplesPerFrame = 2u;
    cfg.enableDenoiser = false;
    for (int f = 0; f < 4; ++f) {
        pt->Render(cornell.camera, cfg);
    }
    CHECK_TRUE(pt->GetAccumulatedSamples() == 8u, "Expected 8 samples before camera move");
    CHECK_TRUE(ExportTexturePFM(pt->GetHDRTexture(), outDir / "before_cam.pfm", true), "Export before_cam failed");

    cornell.camera.SetPosition(glm::vec3(0.45f, 1.30f, 2.50f));
    cornell.camera.SetYawPitch(-100.0f, -10.0f);
    pt->SyncScene(cornell);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 0u, "SyncScene did not reset samples after camera edit");
    CHECK_TRUE(!cornell.camera.IsDirty(), "SyncScene did not consume camera dirty flag");

    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 2u, "Expected 2 samples after reset render");
    CHECK_TRUE(ExportTexturePFM(pt->GetHDRTexture(), outDir / "after_cam.pfm", true), "Export after_cam failed");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F14_T1_03"), "Dirty GL state");
    return 0;
}

int Run_F14_T1_04(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F14_T1_04");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path outDir = ResolveOutDir(args);
    auto pt = PathTracer::Create(64u, 64u, ResolveShadersDir(args));
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(64u, 64u);
    pt->SyncScene(cornell);
    const uint32_t rebuildsBefore = pt->GetBVHRebuildCount();
    CHECK_TRUE(rebuildsBefore == 1u, "Expected initial BVHRebuildCount == 1");

    PathTracerSettings cfg;
    cfg.samplesPerFrame = 2u;
    cfg.enableDenoiser = false;
    for (int f = 0; f < 4; ++f) {
        pt->Render(cornell.camera, cfg);
    }
    CHECK_TRUE(ExportTexturePFM(pt->GetHDRTexture(), outDir / "before_mat.pfm", true), "Export before_mat failed");

    cornell.materials[0].albedo = glm::vec3(0.05f, 0.25f, 0.90f); // Change white walls/floor to blue
    cornell.MarkMaterialsDirty();
    pt->SyncScene(cornell);

    CHECK_TRUE(pt->GetAccumulatedSamples() == 0u, "Material edit must reset accumulated samples");
    CHECK_TRUE(pt->GetBVHRebuildCount() == rebuildsBefore, "Material-only edit must NOT rebuild BVH");

    for (int f = 0; f < 2; ++f) {
        pt->Render(cornell.camera, cfg);
    }
    CHECK_TRUE(pt->GetAccumulatedSamples() == 4u, "Expected 4 samples after material edit");
    CHECK_TRUE(ExportTexturePFM(pt->GetHDRTexture(), outDir / "after_mat.pfm", true), "Export after_mat failed");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F14_T1_04"), "Dirty GL state");
    return 0;
}

int Run_F14_T1_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F14_T1_05");
    CHECK_TRUE(win.has_value(), "GL context failed");

    auto pt = PathTracer::Create(64u, 64u, ResolveShadersDir(args));
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(64u, 64u);
    pt->SyncScene(cornell);

    PathTracerSettings cfg;
    cfg.maxBounces = 4u;
    cfg.samplesPerFrame = 1u;
    cfg.enableNEE = true;
    cfg.enableDenoiser = false;
    for (int f = 0; f < 4; ++f) pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 4u, "Expected 4 samples");

    cfg.maxBounces = 6u;
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 1u, "maxBounces change must reset accumulation");

    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 2u, "Expected 2 samples");

    cfg.enableNEE = false;
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 1u, "enableNEE change must reset accumulation");

    pt->Resize(96u, 64u);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 0u, "Resize must reset accumulation to 0");
    CHECK_TRUE(pt->GetHDRTexture().GetWidth() == 96u && pt->GetHDRTexture().GetHeight() == 64u,
               "HDR texture dimensions did not update on Resize");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F14_T1_05"), "Dirty GL state");
    return 0;
}

int Run_F14_T2_01(const CliArgs& args) {
    // Same capture logic as F14_T1_01; Python checks check_convergence(low, low)==False and (high, low)==False
    return Run_F14_T1_01(args);
}

int Run_F14_T2_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F14_T2_02");
    CHECK_TRUE(win.has_value(), "GL context failed");

    auto pt = PathTracer::Create(64u, 64u, ResolveShadersDir(args));
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(64u, 64u);
    pt->SyncScene(cornell);
    const uint32_t rebuilds1 = pt->GetBVHRebuildCount();

    PathTracerSettings cfg;
    cfg.samplesPerFrame = 2u;
    cfg.enableDenoiser = false;
    pt->Render(cornell.camera, cfg);
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 4u, "Expected 4 samples");

    cornell.entities[6].transform.Translate(glm::vec3(0.15f, 0.0f, 0.0f));
    pt->SyncScene(cornell);
    CHECK_TRUE(pt->GetBVHRebuildCount() == rebuilds1 + 1u,
               "Entity transform edit must increment BVHRebuildCount");
    CHECK_TRUE(pt->GetAccumulatedSamples() == 0u,
               "Geometry transform edit must reset accumulation");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F14_T2_02"), "Dirty GL state");
    return 0;
}

int Run_F14_T2_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F14_T2_03");
    CHECK_TRUE(win.has_value(), "GL context failed");

    auto pt = PathTracer::Create(64u, 64u, ResolveShadersDir(args));
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(64u, 64u);
    pt->SyncScene(cornell);

    PathTracerSettings cfg;
    cfg.samplesPerFrame = 2u;
    cfg.enableDenoiser = false;
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 2u, "Expected 2 samples");

    pt->Resize(0u, 0u);
    pt->Resize(0u, 64u);
    pt->Resize(64u, 0u);
    pt->Resize(64u, 64u); // identical dimensions

    CHECK_TRUE(pt->GetAccumulatedSamples() == 2u, "Zero/same-dim Resize must preserve sample count");
    CHECK_TRUE(pt->GetHDRTexture().GetWidth() == 64u && pt->GetHDRTexture().GetHeight() == 64u,
               "Dimensions changed on no-op Resize");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F14_T2_03"), "Dirty GL state");
    return 0;
}

int Run_F14_T2_04() {
    auto win = CreateHiddenGL46Window("E2E_F14_T2_04");
    CHECK_TRUE(win.has_value(), "GL context failed");

    CHECK_TRUE(!AccumulationBuffer::Create(0u, 32u).has_value(), "Create(0,32) must return nullopt");
    CHECK_TRUE(!AccumulationBuffer::Create(32u, 0u).has_value(), "Create(32,0) must return nullopt");

    auto acc = AccumulationBuffer::Create(16u, 16u);
    CHECK_TRUE(acc.has_value() && acc->IsValid(), "AccumulationBuffer::Create(16,16) failed");

    const std::vector<float> fill(16u * 16u * 4u, 0.75f);
    acc->GetAccumulationTexture(); // const check
    // Write non-zero clear value directly via Texture2D::Clear on non-const handle is private, so use Reset after AdvanceSampleCount
    acc->AdvanceSampleCount(5u);
    CHECK_TRUE(acc->GetSampleCount() == 5u, "AdvanceSampleCount failed");
    acc->Reset();
    CHECK_TRUE(acc->GetSampleCount() == 0u, "Reset did not zero sampleCount");

    const std::vector<float> pix = E2E::ReadTextureRGBA32F(acc->GetAccumulationTexture().GetID(), 16, 16);
    CHECK_TRUE(ValidateFiniteRGBA(pix), "Non-finite pixel after Reset");
    for (float v : pix) {
        CHECK_TRUE(NearFloat(v, 0.0f, 1e-6f), "Reset did not zero RGBA32F accumulation texture");
    }
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F14_T2_04"), "Dirty GL state");
    return 0;
}

int Run_F14_T2_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F14_T2_05");
    CHECK_TRUE(win.has_value(), "GL context failed");

    auto pt = PathTracer::Create(64u, 64u, ResolveShadersDir(args));
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(64u, 64u);
    pt->SyncScene(cornell);

    PathTracerSettings cfg;
    cfg.samplesPerFrame = 1u;
    cfg.enableDenoiser = true;
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 1u, "Expected 1 sample");

    cfg.enableDenoiser = false;
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 2u, "Disabling denoiser must NOT reset samples");

    cfg.enableDenoiser = true;
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetAccumulatedSamples() == 3u, "Enabling denoiser must NOT reset samples");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F14_T2_05"), "Dirty GL state");
    return 0;
}

// ============================================================================
// F15 — 3-Pass A-Trous Wavelet Denoiser
// ============================================================================

void BuildSyntheticStepEdgeInputs(
    uint32_t w,
    uint32_t h,
    std::vector<float>& colorRGBA,
    std::vector<float>& albedoRGBA,
    std::vector<float>& normalRGBA)
{
    colorRGBA.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    albedoRGBA.resize(colorRGBA.size());
    normalRGBA.resize(colorRGBA.size());

    uint32_t rng = 0x13579BDFu;
    auto nextNoise = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        const float u = static_cast<float>((rng >> 8) & 0xFFFFu) / 65535.0f;
        return (u - 0.5f) * 0.24f; // [-0.12, +0.12]
    };

    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            const bool rightHalf = (x >= (w / 2u));
            const float n = nextNoise();
            if (!rightHalf) {
                const float c = std::clamp(0.22f + n, 0.02f, 0.98f);
                colorRGBA[idx + 0u] = c;
                colorRGBA[idx + 1u] = c;
                colorRGBA[idx + 2u] = c;
                colorRGBA[idx + 3u] = 1.0f;

                albedoRGBA[idx + 0u] = 0.2f;
                albedoRGBA[idx + 1u] = 0.2f;
                albedoRGBA[idx + 2u] = 0.8f;
                albedoRGBA[idx + 3u] = 1.0f;

                normalRGBA[idx + 0u] = 0.0f;
                normalRGBA[idx + 1u] = 0.0f;
                normalRGBA[idx + 2u] = 1.0f;
                normalRGBA[idx + 3u] = 1.0f;
            } else {
                const float c = std::clamp(0.82f + n, 0.02f, 0.98f);
                colorRGBA[idx + 0u] = c;
                colorRGBA[idx + 1u] = c;
                colorRGBA[idx + 2u] = c;
                colorRGBA[idx + 3u] = 1.0f;

                albedoRGBA[idx + 0u] = 0.8f;
                albedoRGBA[idx + 1u] = 0.2f;
                albedoRGBA[idx + 2u] = 0.2f;
                albedoRGBA[idx + 3u] = 1.0f;

                normalRGBA[idx + 0u] = 1.0f;
                normalRGBA[idx + 1u] = 0.0f;
                normalRGBA[idx + 2u] = 0.0f;
                normalRGBA[idx + 3u] = 1.0f;
            }
        }
    }
}

int Run_F15_T1_01(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F15_T1_01");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path shadersDir = ResolveShadersDir(args);
    const fs::path outDir = ResolveOutDir(args);

    auto ptNoisy = PathTracer::Create(128u, 128u, shadersDir);
    auto ptDen = PathTracer::Create(128u, 128u, shadersDir);
    CHECK_TRUE(ptNoisy.has_value() && ptDen.has_value(), "PathTracer::Create failed");

    Scene c1, c2;
    BuiltinScenes::LoadCornellBox(c1);
    BuiltinScenes::LoadCornellBox(c2);
    c1.camera.SetViewportSize(128u, 128u);
    c2.camera.SetViewportSize(128u, 128u);
    ptNoisy->SyncScene(c1);
    ptDen->SyncScene(c2);

    PathTracerSettings cfgNoisy;
    cfgNoisy.maxBounces = 8u;
    cfgNoisy.samplesPerFrame = 2u;
    cfgNoisy.enableDenoiser = false;
    ptNoisy->Render(c1.camera, cfgNoisy);

    PathTracerSettings cfgDen = cfgNoisy;
    cfgDen.enableDenoiser = true;
    ptDen->Render(c2.camera, cfgDen);

    CHECK_TRUE(ExportTexturePFM(ptNoisy->GetOutputTexture(), outDir / "cornell_noisy.pfm", true),
               "Export cornell_noisy.pfm failed");
    CHECK_TRUE(ExportTexturePFM(ptDen->GetOutputTexture(), outDir / "cornell_denoised.pfm", true),
               "Export cornell_denoised.pfm failed");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F15_T1_01"), "Dirty GL state");
    return 0;
}

int Run_F15_T1_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F15_T1_02");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path outDir = ResolveOutDir(args);
    auto denoiser = ATrousDenoiser::Create(64u, 64u, ResolveShadersDir(args));
    CHECK_TRUE(denoiser.has_value() && denoiser->IsValid(), "ATrousDenoiser::Create failed");

    std::vector<float> colorData, albedoData, normalData;
    BuildSyntheticStepEdgeInputs(64u, 64u, colorData, albedoData, normalData);

    auto colorTex = Texture2D::Create(64u, 64u, TextureFormat::RGBA32F, TextureFilter::Nearest);
    auto albedoTex = Texture2D::Create(64u, 64u, TextureFormat::RGBA16F, TextureFilter::Nearest);
    auto normalTex = Texture2D::Create(64u, 64u, TextureFormat::RGBA16F, TextureFilter::Nearest);
    CHECK_TRUE(colorTex && albedoTex && normalTex, "Texture creation failed");

    colorTex->SetData(colorData.data(), GL_RGBA, GL_FLOAT);
    albedoTex->SetData(albedoData.data(), GL_RGBA, GL_FLOAT);
    normalTex->SetData(normalData.data(), GL_RGBA, GL_FLOAT);

    DenoiserSettings ds;
    ds.phiColor = 2.0f;
    ds.phiNormal = 0.15f;
    ds.phiAlbedo = 0.20f;
    denoiser->Denoise(*colorTex, *albedoTex, *normalTex, ds);

    CHECK_TRUE(WritePFMFromRGBA(outDir / "synth_noisy.pfm", 64, 64, colorData, false), "Write synth_noisy failed");
    CHECK_TRUE(ExportTexturePFM(denoiser->GetOutputTexture(), outDir / "synth_denoised.pfm", false),
               "Export synth_denoised failed");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F15_T1_02"), "Dirty GL state");
    return 0;
}

int Run_F15_T1_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F15_T1_03");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path outDir = ResolveOutDir(args);
    auto pt = PathTracer::Create(96u, 96u, ResolveShadersDir(args));
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");

    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(96u, 96u);
    pt->SyncScene(cornell);

    PathTracerSettings cfg;
    cfg.samplesPerFrame = 2u;
    cfg.enableDenoiser = true;
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetOutputTexture().GetID() == pt->GetDenoisedTexture().GetID(),
               "GetOutputTexture must return GetDenoisedTexture when enableDenoiser=true");
    CHECK_TRUE(ExportTexturePFM(pt->GetOutputTexture(), outDir / "den_on.pfm", true), "Export den_on failed");

    cfg.enableDenoiser = false;
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetOutputTexture().GetID() == pt->GetHDRTexture().GetID(),
               "GetOutputTexture must return GetHDRTexture when enableDenoiser=false");
    CHECK_TRUE(ExportTexturePFM(pt->GetOutputTexture(), outDir / "den_off.pfm", true), "Export den_off failed");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F15_T1_03"), "Dirty GL state");
    return 0;
}

int Run_F15_T1_04(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F15_T1_04");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path shadersDir = ResolveShadersDir(args);
    // 1. Direct synthetic silhouette test: sky (normal.w == 0) adjacent to bright geometry
    {
        auto denoiser = ATrousDenoiser::Create(64u, 64u, shadersDir);
        CHECK_TRUE(denoiser.has_value(), "ATrousDenoiser::Create failed");

        std::vector<float> col(64u * 64u * 4u);
        std::vector<float> alb(col.size());
        std::vector<float> nrm(col.size());
        for (uint32_t y = 0u; y < 64u; ++y) {
            for (uint32_t x = 0u; x < 64u; ++x) {
                const size_t i = (static_cast<size_t>(y) * 64u + x) * 4u;
                if (x < 32u) {
                    // Sky pixel
                    col[i] = 0.1f; col[i + 1u] = 0.3f; col[i + 2u] = 0.8f; col[i + 3u] = 1.0f;
                    alb[i] = 0.0f; alb[i + 1u] = 0.0f; alb[i + 2u] = 0.0f; alb[i + 3u] = 0.0f;
                    nrm[i] = 0.0f; nrm[i + 1u] = 0.0f; nrm[i + 2u] = 0.0f; nrm[i + 3u] = 0.0f;
                } else {
                    // Bright red geometry pixel
                    col[i] = 0.9f; col[i + 1u] = 0.1f; col[i + 2u] = 0.1f; col[i + 3u] = 1.0f;
                    alb[i] = 0.9f; alb[i + 1u] = 0.1f; alb[i + 2u] = 0.1f; alb[i + 3u] = 1.0f;
                    nrm[i] = 0.0f; nrm[i + 1u] = 0.0f; nrm[i + 2u] = 1.0f; nrm[i + 3u] = 1.0f;
                }
            }
        }
        auto cTex = Texture2D::Create(64u, 64u, TextureFormat::RGBA32F, TextureFilter::Nearest);
        auto aTex = Texture2D::Create(64u, 64u, TextureFormat::RGBA16F, TextureFilter::Nearest);
        auto nTex = Texture2D::Create(64u, 64u, TextureFormat::RGBA16F, TextureFilter::Nearest);
        cTex->SetData(col.data(), GL_RGBA, GL_FLOAT);
        aTex->SetData(alb.data(), GL_RGBA, GL_FLOAT);
        nTex->SetData(nrm.data(), GL_RGBA, GL_FLOAT);

        denoiser->Denoise(*cTex, *aTex, *nTex);
        const std::vector<float> out = E2E::ReadTextureRGBA32F(denoiser->GetOutputTexture().GetID(), 64, 64);
        CHECK_TRUE(ValidateFiniteRGBA(out), "Non-finite output in silhouette test");
        for (uint32_t y = 0u; y < 64u; ++y) {
            for (uint32_t x = 0u; x < 32u; ++x) {
                const size_t i = (static_cast<size_t>(y) * 64u + x) * 4u;
                CHECK_TRUE(NearVec3({out[i], out[i + 1u], out[i + 2u]}, {0.1f, 0.3f, 0.8f}, 1e-4f),
                           "Sky pixel corrupted across geometry silhouette");
            }
        }
    }

    // 2. Real PBR Showcase sky silhouette preservation
    {
        auto pt = PathTracer::Create(64u, 64u, shadersDir);
        CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");
        Scene pbr;
        CHECK_TRUE(BuiltinScenes::LoadPBRShowcase(pbr, ResolveAssetsDir(args)), "LoadPBRShowcase failed");
        pbr.camera.SetViewportSize(64u, 64u);
        pt->SyncScene(pbr);

        PathTracerSettings cfg;
        cfg.samplesPerFrame = 2u;
        cfg.enableDenoiser = true;
        pt->Render(pbr.camera, cfg);

        const std::vector<float> hdr = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), 64, 64);
        const std::vector<float> den = E2E::ReadTextureRGBA32F(pt->GetDenoisedTexture().GetID(), 64, 64);
        const std::vector<float> nrm = E2E::ReadTextureRGBA32F(pt->GetNormalGBuffer().GetID(), 64, 64);
        int skyCount = 0;
        for (size_t i = 0; i < nrm.size(); i += 4u) {
            if (nrm[i + 3u] < 0.5f) {
                ++skyCount;
                CHECK_TRUE(NearVec3({hdr[i], hdr[i + 1u], hdr[i + 2u]}, {den[i], den[i + 1u], den[i + 2u]}, 1e-4f),
                           "PBR Showcase sky pixel altered by denoiser");
            }
        }
        CHECK_TRUE(skyCount > 50, "Expected sky pixels in PBR Showcase");
    }

    CHECK_TRUE(GLCheck::VerifyCleanGLState("F15_T1_04"), "Dirty GL state");
    return 0;
}

int Run_F15_T1_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F15_T1_05");
    CHECK_TRUE(win.has_value(), "GL context failed");

    auto denoiser = ATrousDenoiser::Create(128u, 128u, ResolveShadersDir(args));
    CHECK_TRUE(denoiser.has_value(), "ATrousDenoiser::Create failed");

    for (const auto& dims : { std::pair{240u, 135u}, std::pair{64u, 64u} }) {
        const uint32_t w = dims.first;
        const uint32_t h = dims.second;
        denoiser->Resize(w, h);
        CHECK_TRUE(denoiser->GetWidth() == w && denoiser->GetHeight() == h, "Denoiser size mismatch after Resize");
        CHECK_TRUE(denoiser->GetOutputTexture().GetWidth() == w && denoiser->GetOutputTexture().GetHeight() == h,
                   "Output texture size mismatch after Resize");

        std::vector<float> col, alb, nrm;
        BuildSyntheticStepEdgeInputs(w, h, col, alb, nrm);
        auto cTex = Texture2D::Create(w, h, TextureFormat::RGBA32F, TextureFilter::Nearest);
        auto aTex = Texture2D::Create(w, h, TextureFormat::RGBA16F, TextureFilter::Nearest);
        auto nTex = Texture2D::Create(w, h, TextureFormat::RGBA16F, TextureFilter::Nearest);
        cTex->SetData(col.data(), GL_RGBA, GL_FLOAT);
        aTex->SetData(alb.data(), GL_RGBA, GL_FLOAT);
        nTex->SetData(nrm.data(), GL_RGBA, GL_FLOAT);

        denoiser->Denoise(*cTex, *aTex, *nTex);
        const std::vector<float> out = E2E::ReadTextureRGBA32F(denoiser->GetOutputTexture().GetID(),
                                                               static_cast<int>(w), static_cast<int>(h));
        CHECK_TRUE(ValidateFiniteRGBA(out), "Non-finite pixel after Resize + Denoise");
    }
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F15_T1_05"), "Dirty GL state");
    return 0;
}

int Run_F15_T2_01(const CliArgs& args) {
    // Exports the same synthetic step-edge noisy + A-Trous denoised PFMs; Python compares against 5x5 uniform box blur
    return Run_F15_T1_02(args);
}

int Run_F15_T2_02(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F15_T2_02");
    CHECK_TRUE(win.has_value(), "GL context failed");

    auto denoiser = ATrousDenoiser::Create(32u, 32u, ResolveShadersDir(args));
    CHECK_TRUE(denoiser.has_value(), "ATrousDenoiser::Create failed");

    std::vector<float> col, alb, nrm;
    BuildSyntheticStepEdgeInputs(32u, 32u, col, alb, nrm);
    auto cTex = Texture2D::Create(32u, 32u, TextureFormat::RGBA32F, TextureFilter::Nearest);
    auto aTex = Texture2D::Create(32u, 32u, TextureFormat::RGBA16F, TextureFilter::Nearest);
    auto nTex = Texture2D::Create(32u, 32u, TextureFormat::RGBA16F, TextureFilter::Nearest);
    cTex->SetData(col.data(), GL_RGBA, GL_FLOAT);
    aTex->SetData(alb.data(), GL_RGBA, GL_FLOAT);
    nTex->SetData(nrm.data(), GL_RGBA, GL_FLOAT);

    DenoiserSettings zeroPhi{ 0.0f, 0.0f, 0.0f };
    denoiser->Denoise(*cTex, *aTex, *nTex, zeroPhi);
    CHECK_TRUE(ValidateFiniteRGBA(E2E::ReadTextureRGBA32F(denoiser->GetOutputTexture().GetID(), 32, 32)),
               "Zero phi produced NaN/Inf");

    DenoiserSettings hugePhi{ 1e6f, 1e6f, 1e6f };
    denoiser->Denoise(*cTex, *aTex, *nTex, hugePhi);
    CHECK_TRUE(ValidateFiniteRGBA(E2E::ReadTextureRGBA32F(denoiser->GetOutputTexture().GetID(), 32, 32)),
               "Huge phi produced NaN/Inf");

    CHECK_TRUE(GLCheck::VerifyCleanGLState("F15_T2_02"), "Dirty GL state");
    return 0;
}

int Run_F15_T2_03(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F15_T2_03");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path shadersDir = ResolveShadersDir(args);
    for (const auto& dims : { std::pair{1u, 1u}, std::pair{137u, 79u} }) {
        const uint32_t w = dims.first;
        const uint32_t h = dims.second;
        auto denoiser = ATrousDenoiser::Create(w, h, shadersDir);
        CHECK_TRUE(denoiser.has_value(), "ATrousDenoiser::Create failed");

        denoiser->Resize(0u, 0u);
        CHECK_TRUE(denoiser->GetWidth() == w && denoiser->GetHeight() == h, "Resize(0,0) modified size");

        std::vector<float> col, alb, nrm;
        BuildSyntheticStepEdgeInputs(w, h, col, alb, nrm);
        auto cTex = Texture2D::Create(w, h, TextureFormat::RGBA32F, TextureFilter::Nearest);
        auto aTex = Texture2D::Create(w, h, TextureFormat::RGBA16F, TextureFilter::Nearest);
        auto nTex = Texture2D::Create(w, h, TextureFormat::RGBA16F, TextureFilter::Nearest);
        cTex->SetData(col.data(), GL_RGBA, GL_FLOAT);
        aTex->SetData(alb.data(), GL_RGBA, GL_FLOAT);
        nTex->SetData(nrm.data(), GL_RGBA, GL_FLOAT);

        denoiser->Denoise(*cTex, *aTex, *nTex);
        const std::vector<float> out = E2E::ReadTextureRGBA32F(denoiser->GetOutputTexture().GetID(),
                                                               static_cast<int>(w), static_cast<int>(h));
        CHECK_TRUE(ValidateFiniteRGBA(out), "Non-finite output on extreme resolution");
    }
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F15_T2_03"), "Dirty GL state");
    return 0;
}

int Run_F15_T2_04(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F15_T2_04");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path shadersDir = ResolveShadersDir(args);
    CHECK_TRUE(!ATrousDenoiser::Create(0u, 64u, shadersDir).has_value(), "Create(0,64) must fail");
    CHECK_TRUE(!ATrousDenoiser::Create(64u, 0u, shadersDir).has_value(), "Create(64,0) must fail");
    CHECK_TRUE(!ATrousDenoiser::Create(64u, 64u, "/nonexistent/shaders_xyz_999").has_value(),
               "Create with invalid shadersDir must fail");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F15_T2_04"), "Dirty GL state");
    return 0;
}

int Run_F15_T2_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F15_T2_05");
    CHECK_TRUE(win.has_value(), "GL context failed");

    const fs::path shadersDir = ResolveShadersDir(args);

    // 1. Bypass mode: enableDenoiser=false -> GetOutputTexture() == GetHDRTexture()
    auto pt = PathTracer::Create(64u, 64u, shadersDir);
    CHECK_TRUE(pt.has_value(), "PathTracer::Create failed");
    Scene cornell;
    BuiltinScenes::LoadCornellBox(cornell);
    cornell.camera.SetViewportSize(64u, 64u);
    pt->SyncScene(cornell);
    PathTracerSettings cfg;
    cfg.enableDenoiser = false;
    pt->Render(cornell.camera, cfg);
    CHECK_TRUE(pt->GetOutputTexture().GetID() == pt->GetHDRTexture().GetID(),
               "Bypass mode must point directly to HDRTexture");
    const std::vector<float> hdr = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), 64, 64);
    const std::vector<float> out = E2E::ReadTextureRGBA32F(pt->GetOutputTexture().GetID(), 64, 64);
    CHECK_TRUE(ComputeMAERGBA(hdr, out) == 0.0f, "Bypass output not bit-identical to HDR");

    // 2. All-zero color input -> exact 0.0 everywhere
    auto denoiser = ATrousDenoiser::Create(32u, 32u, shadersDir);
    CHECK_TRUE(denoiser.has_value(), "ATrousDenoiser::Create failed");
    std::vector<float> zeros(32u * 32u * 4u, 0.0f);
    std::vector<float> alb(32u * 32u * 4u, 0.5f);
    std::vector<float> nrm(32u * 32u * 4u, 0.0f);
    for (size_t i = 0; i < nrm.size(); i += 4u) {
        nrm[i + 2u] = 1.0f;
        nrm[i + 3u] = 1.0f;
    }
    auto cTex = Texture2D::Create(32u, 32u, TextureFormat::RGBA32F, TextureFilter::Nearest);
    auto aTex = Texture2D::Create(32u, 32u, TextureFormat::RGBA16F, TextureFilter::Nearest);
    auto nTex = Texture2D::Create(32u, 32u, TextureFormat::RGBA16F, TextureFilter::Nearest);
    cTex->SetData(zeros.data(), GL_RGBA, GL_FLOAT);
    aTex->SetData(alb.data(), GL_RGBA, GL_FLOAT);
    nTex->SetData(nrm.data(), GL_RGBA, GL_FLOAT);

    denoiser->Denoise(*cTex, *aTex, *nTex);
    const std::vector<float> zeroOut = E2E::ReadTextureRGBA32F(denoiser->GetOutputTexture().GetID(), 32, 32);
    CHECK_TRUE(ValidateFiniteRGBA(zeroOut), "All-zero denoise produced NaN/Inf");
    for (size_t i = 0; i < zeroOut.size(); i += 4u) {
        CHECK_TRUE(NearVec3({zeroOut[i], zeroOut[i + 1u], zeroOut[i + 2u]}, {0.0f, 0.0f, 0.0f}, 1e-6f),
                   "All-zero denoise output non-zero");
    }

    CHECK_TRUE(GLCheck::VerifyCleanGLState("F15_T2_05"), "Dirty GL state");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const CliArgs args = ParseArgs(argc, argv);
    if (args.caseId.empty()) {
        std::cerr << "Usage: pathtracer_contract_test --case <TEST_ID> [--out-dir <DIR>]\n";
        return 2;
    }

    Logger::SetMinLevel(LogLevel::Warn);

    if (args.caseId == "F12_T1_01") return Run_F12_T1_01();
    if (args.caseId == "F12_T1_02") return Run_F12_T1_02(args);
    if (args.caseId == "F12_T1_03") return Run_F12_T1_03();
    if (args.caseId == "F12_T1_04") return Run_F12_T1_04();
    if (args.caseId == "F12_T1_05") return Run_F12_T1_05(args);
    if (args.caseId == "F12_T2_01") return Run_F12_T2_01();
    if (args.caseId == "F12_T2_02") return Run_F12_T2_02(args);
    if (args.caseId == "F12_T2_03") return Run_F12_T2_03();
    if (args.caseId == "F12_T2_04") return Run_F12_T2_04();
    if (args.caseId == "F12_T2_05") return Run_F12_T2_05();

    if (args.caseId == "F13_T1_01") return Run_F13_T1_01(args);
    if (args.caseId == "F13_T1_02") return Run_F13_T1_02(args);
    if (args.caseId == "F13_T1_03") return Run_F13_T1_03(args);
    if (args.caseId == "F13_T1_04") return Run_F13_T1_04(args);
    if (args.caseId == "F13_T1_05") return Run_F13_T1_05(args);
    if (args.caseId == "F13_T2_01") return Run_F13_T2_01(args);
    if (args.caseId == "F13_T2_02") return Run_F13_T2_02(args);
    if (args.caseId == "F13_T2_03") return Run_F13_T2_03(args);
    if (args.caseId == "F13_T2_04") return Run_F13_T2_04(args);
    if (args.caseId == "F13_T2_05") return Run_F13_T2_05(args);
    if (args.caseId == "F13_T2_06") return Run_F13_T2_06(args);

    if (args.caseId == "F14_T1_01") return Run_F14_T1_01(args);
    if (args.caseId == "F14_T1_02") return Run_F14_T1_02(args);
    if (args.caseId == "F14_T1_03") return Run_F14_T1_03(args);
    if (args.caseId == "F14_T1_04") return Run_F14_T1_04(args);
    if (args.caseId == "F14_T1_05") return Run_F14_T1_05(args);
    if (args.caseId == "F14_T2_01") return Run_F14_T2_01(args);
    if (args.caseId == "F14_T2_02") return Run_F14_T2_02(args);
    if (args.caseId == "F14_T2_03") return Run_F14_T2_03(args);
    if (args.caseId == "F14_T2_04") return Run_F14_T2_04();
    if (args.caseId == "F14_T2_05") return Run_F14_T2_05(args);

    if (args.caseId == "F15_T1_01") return Run_F15_T1_01(args);
    if (args.caseId == "F15_T1_02") return Run_F15_T1_02(args);
    if (args.caseId == "F15_T1_03") return Run_F15_T1_03(args);
    if (args.caseId == "F15_T1_04") return Run_F15_T1_04(args);
    if (args.caseId == "F15_T1_05") return Run_F15_T1_05(args);
    if (args.caseId == "F15_T2_01") return Run_F15_T2_01(args);
    if (args.caseId == "F15_T2_02") return Run_F15_T2_02(args);
    if (args.caseId == "F15_T2_03") return Run_F15_T2_03(args);
    if (args.caseId == "F15_T2_04") return Run_F15_T2_04(args);
    if (args.caseId == "F15_T2_05") return Run_F15_T2_05(args);

    std::cerr << "Unknown --case: " << args.caseId << "\n";
    return 2;
}
