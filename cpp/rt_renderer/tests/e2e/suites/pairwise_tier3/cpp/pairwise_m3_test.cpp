// Pairwise Tier 3 C++ Interface Contract Tests — M3 PathTracer (P06, P11, P13, P14, P15, P16, P17, P18)
// Built iff RealityTransformerPathTracer, Scene, RHI, and Core exist.

#include "e2e_gl_helpers.hpp"

#include "core/Window.h"
#include "pathtracer/BVHBuilder.h"
#include "pathtracer/GPULayoutVerifier.h"
#include "pathtracer/GPUStructs.h"
#include "pathtracer/PathTracer.h"
#include "rhi/ComputeShader.h"
#include "rhi/GLCheck.h"
#include "scene/BuiltinScenes.h"
#include "scene/ModelLoader.h"
#include "scene/Scene.h"

#include <glm/geometric.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace RealityTransformer;

struct CliArgs {
    std::string caseId;
    fs::path outA;
    fs::path outB;
};

CliArgs ParseArgs(int argc, char** argv) {
    CliArgs args;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--case") {
            args.caseId = argv[++i];
        } else if (key == "--out-a") {
            args.outA = argv[++i];
        } else if (key == "--out-b") {
            args.outB = argv[++i];
        }
    }
    return args;
}

std::optional<Window> CreateHiddenGL46Window(const char* title) {
    WindowSpec spec{};
    spec.title = title;
    spec.width = 320;
    spec.height = 240;
    spec.visible = false;
    spec.debugContext = true;
    return Window::Create(spec);
}

fs::path ResolveShadersDir() {
    fs::path p = PathTracer::ResolveDefaultShadersDir();
    if (fs::exists(p / "pathtracer" / "pathtrace.comp")) {
        return p;
    }
#ifdef REALITY_SHADERS_DIR
    fs::path defShaders(REALITY_SHADERS_DIR);
    if (fs::exists(defShaders / "pathtracer" / "pathtrace.comp")) {
        return defShaders;
    }
#endif
    return p;
}

fs::path ResolveAssetsDir() {
    fs::path p = BuiltinScenes::ResolveDefaultAssetsRoot();
    if (fs::exists(p / "models")) {
        return p;
    }
#ifdef REALITY_ASSETS_DIR
    fs::path defAssets(REALITY_ASSETS_DIR);
    if (fs::exists(defAssets / "models")) {
        return defAssets;
    }
#endif
    return p;
}

bool WritePFM_RGBA32F_AsRGB(const fs::path& path, int width, int height, const std::vector<float>& rgba) {
    if (width <= 0 || height <= 0 ||
        rgba.size() < static_cast<size_t>(width) * static_cast<size_t>(height) * 4u) {
        return false;
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        return false;
    }
    out << "PF\n" << width << " " << height << "\n-1.0\n";
    // glGetTextureImage yields bottom-to-top row order, which matches PFM specification directly.
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
            const float rgb[3] = {rgba[idx], rgba[idx + 1u], rgba[idx + 2u]};
            out.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
        }
    }
    return static_cast<bool>(out);
}

bool ValidateFiniteNonZeroRGBA(const std::vector<float>& rgba) {
    bool hasPositive = false;
    for (float v : rgba) {
        if (!std::isfinite(v)) {
            return false;
        }
        if (v > 1e-4f) {
            hasPositive = true;
        }
    }
    return hasPositive;
}

// CPU ray-AABB and Moller-Trumbore reference helpers for P13
bool CpuIntersectAABB(const glm::vec3& orig, const glm::vec3& invDir, const glm::vec3& bmin, const glm::vec3& bmax, float tMax) {
    float t0 = 0.0f;
    float t1 = tMax;
    for (int a = 0; a < 3; ++a) {
        const float minVal = (bmin[a] - orig[a]) * invDir[a];
        const float maxVal = (bmax[a] - orig[a]) * invDir[a];
        const float nearT = std::min(minVal, maxVal);
        const float farT = std::max(minVal, maxVal);
        t0 = std::max(t0, nearT);
        t1 = std::min(t1, farT);
        if (t0 > t1) {
            return false;
        }
    }
    return true;
}

bool CpuIntersectTri(const glm::vec3& orig, const glm::vec3& dir, const TriangleGPU& tri, float tMax, float& outT) {
    const glm::vec3 v0(tri.v0_u0);
    const glm::vec3 v1(tri.v1_v0);
    const glm::vec3 v2(tri.v2_u1);
    const glm::vec3 e1 = v1 - v0;
    const glm::vec3 e2 = v2 - v0;
    const glm::vec3 pvec = glm::cross(dir, e2);
    const float det = glm::dot(e1, pvec);
    if (std::abs(det) < 1e-8f) {
        return false;
    }
    const float invDet = 1.0f / det;
    const glm::vec3 tvec = orig - v0;
    const float u = glm::dot(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) {
        return false;
    }
    const glm::vec3 qvec = glm::cross(tvec, e1);
    const float v = glm::dot(dir, qvec) * invDet;
    if (v < 0.0f || (u + v) > 1.0f) {
        return false;
    }
    const float t = glm::dot(e2, qvec) * invDet;
    if (t < 1e-4f || t >= tMax) {
        return false;
    }
    outT = t;
    return true;
}

bool CpuTraceBVH(const BVHBuildResult& bvh, const glm::vec3& orig, const glm::vec3& dir, float& outT, uint32_t& outTri) {
    outT = std::numeric_limits<float>::max();
    outTri = kInvalidGPUIindex;
    if (bvh.nodes.empty()) {
        return false;
    }
    const glm::vec3 invDir(
        std::abs(dir.x) > 1e-12f ? 1.0f / dir.x : 1e12f,
        std::abs(dir.y) > 1e-12f ? 1.0f / dir.y : 1e12f,
        std::abs(dir.z) > 1e-12f ? 1.0f / dir.z : 1e12f);

    if (!CpuIntersectAABB(orig, invDir, glm::vec3(bvh.nodes[0].minLeft), glm::vec3(bvh.nodes[0].maxCount), outT)) {
        return false;
    }

    std::array<uint32_t, 65> stack{};
    int sp = 0;
    uint32_t cur = 0u;
    bool hitAny = false;

    while (true) {
        const BVHNodeGPU& node = bvh.nodes[cur];
        const uint32_t leftFirst = std::bit_cast<uint32_t>(node.minLeft.w);
        const uint32_t primCount = std::bit_cast<uint32_t>(node.maxCount.w);

        if (primCount > 0u) {
            for (uint32_t i = 0u; i < primCount; ++i) {
                const uint32_t tid = leftFirst + i;
                float tHit = 0.0f;
                if (CpuIntersectTri(orig, dir, bvh.triangles[tid], outT, tHit)) {
                    outT = tHit;
                    outTri = tid;
                    hitAny = true;
                }
            }
            if (sp == 0) {
                break;
            }
            cur = stack[--sp];
        } else {
            const uint32_t leftIdx = leftFirst;
            const uint32_t rightIdx = leftFirst + 1u;
            const bool hl = CpuIntersectAABB(orig, invDir, glm::vec3(bvh.nodes[leftIdx].minLeft), glm::vec3(bvh.nodes[leftIdx].maxCount), outT);
            const bool hr = CpuIntersectAABB(orig, invDir, glm::vec3(bvh.nodes[rightIdx].minLeft), glm::vec3(bvh.nodes[rightIdx].maxCount), outT);
            if (hl && hr) {
                if (sp < 64) {
                    stack[static_cast<size_t>(sp++)] = rightIdx;
                }
                cur = leftIdx;
            } else if (hl) {
                cur = leftIdx;
            } else if (hr) {
                cur = rightIdx;
            } else {
                if (sp == 0) {
                    break;
                }
                cur = stack[--sp];
            }
        }
    }
    return hitAny;
}

// P06 (F5 + F11): ComputeShader compiled via ShaderPreprocessor passes GPULayoutVerifier across all SSBOs/UBOs
int Run_P06() {
    auto win = CreateHiddenGL46Window("E2E_PW_P06");
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    const fs::path shadersDir = ResolveShadersDir();
    ShaderPreprocessOptions opts;
    opts.includeDirs = {shadersDir, shadersDir / "common"};

    std::string errLog;
    auto ptShader = ComputeShader::CreateFromFile(shadersDir / "pathtracer" / "pathtrace.comp", opts, &errLog);
    if (!ptShader || !ptShader->IsValid()) {
        std::cerr << "pathtrace.comp compile failed: " << errLog << "\n";
        return 1;
    }
    auto atrousShader = ComputeShader::CreateFromFile(shadersDir / "pathtracer" / "atrous.comp", opts, &errLog);
    if (!atrousShader || !atrousShader->IsValid()) {
        std::cerr << "atrous.comp compile failed: " << errLog << "\n";
        return 1;
    }

    if (!GPULayoutVerifier::VerifyAll(shadersDir) || !GPULayoutVerifier::VerifyUBOs(shadersDir)) {
        std::cerr << "GPULayoutVerifier failed\n";
        return 1;
    }

    const auto bvh = E2E::IntrospectSSBOLayout(ptShader->GetID(), "BVHBuffer", {"nodes[0].minLeft", "nodes[0].maxCount"});
    const auto tri = E2E::IntrospectSSBOLayout(ptShader->GetID(), "TriangleBuffer", {"triangles[0].v0_u0", "triangles[0].meta"});
    const auto mat = E2E::IntrospectSSBOLayout(ptShader->GetID(), "MaterialBuffer", {"materials[0].albedo_roughness", "materials[0].texIndices_flags"});
    const auto lgt = E2E::IntrospectSSBOLayout(ptShader->GetID(), "LightBuffer", {"lights[0].v0_area", "lights[0].emission_pdf"});

    if (!bvh.valid || bvh.members[0].topLevelArrayStride != 32 ||
        !tri.valid || tri.members[0].topLevelArrayStride != 112 ||
        !mat.valid || mat.members[0].topLevelArrayStride != 64 ||
        !lgt.valid || lgt.members[0].topLevelArrayStride != 64) {
        std::cerr << "SSBO stride introspection mismatch\n";
        return 1;
    }

    ComputeShader::Unbind();
    return GLCheck::VerifyCleanGLState("P06", {0u, 0u, true, true}) ? 0 : 1;
}

// P11 (F8 + F11): Material field updates pack byte-accurately into 64B MaterialGPU without BVH rebuild
int Run_P11() {
    auto win = CreateHiddenGL46Window("E2E_PW_P11");
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    const fs::path shadersDir = ResolveShadersDir();
    auto pt = PathTracer::Create(32, 32, shadersDir);
    if (!pt || !pt->IsValid()) {
        std::cerr << "PathTracer::Create failed\n";
        return 1;
    }

    Scene scene;
    Material mat;
    mat.name = "CustomTestMat";
    mat.albedo = glm::vec3(0.25f, 0.50f, 0.75f);
    mat.roughness = 0.32f;
    mat.metallic = 0.64f;
    mat.ior = 1.45f;
    mat.transmission = 0.85f;
    mat.emissionColor = glm::vec3(1.0f, 0.4f, 0.2f);
    mat.emissionStrength = 3.5f;
    mat.absorptionDensity = 0.125f;
    mat.flags = MaterialFlags::DoubleSided;
    const uint32_t matIdx = scene.AddMaterial(mat);

    Mesh triMesh;
    triMesh.name = "SingleTri";
    triMesh.defaultMaterialIndex = static_cast<int32_t>(matIdx);
    triMesh.vertices = {
        Vertex{{-1.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}},
        Vertex{{ 1.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f}},
        Vertex{{ 0.0f,  1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.5f, 1.0f}},
    };
    triMesh.indices = {0u, 1u, 2u};
    triMesh.ComputeBounds();
    const uint32_t meshIdx = scene.AddMesh(std::move(triMesh));
    scene.CreateEntity("Tri", static_cast<int32_t>(meshIdx), static_cast<int32_t>(matIdx));
    scene.camera.SetViewportSize(32, 32);

    pt->SyncScene(scene);
    PathTracerSettings settings;
    settings.enableDenoiser = false;

    // Clear SSBO binding 2 beforehand so readMaterialGPU proves PathTracer::Render()
    // binds MaterialBuffer at GL_SHADER_STORAGE_BUFFER index 2 per std430 contract.
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2u, 0u);
    pt->Render(scene.camera, settings);

    auto readMaterialGPU = [&](MaterialGPU& outGpu) -> bool {
        GLint bufId = 0;
        glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, 2u, &bufId);
        if (bufId <= 0 || glIsBuffer(static_cast<GLuint>(bufId)) != GL_TRUE) {
            return false;
        }
        GLint64 bufSize = 0;
        glGetNamedBufferParameteri64v(static_cast<GLuint>(bufId), GL_BUFFER_SIZE, &bufSize);
        if (bufSize < static_cast<GLint64>(sizeof(MaterialGPU))) {
            return false;
        }
        glGetNamedBufferSubData(static_cast<GLuint>(bufId), 0, sizeof(MaterialGPU), &outGpu);
        return glGetError() == GL_NO_ERROR;
    };

    auto packExpected = [](const Material& m) {
        MaterialGPU g{};
        g.albedo_roughness = glm::vec4(m.albedo, m.roughness);
        g.emission_strength = glm::vec4(m.emissionColor, m.emissionStrength);
        g.pbrParams = glm::vec4(m.metallic, m.ior, m.transmission, m.absorptionDensity);
        g.texIndices_flags = glm::uvec4(kInvalidGPUIindex, kInvalidGPUIindex, kInvalidGPUIindex, m.flags);
        return g;
    };

    MaterialGPU gpu0{};
    if (!readMaterialGPU(gpu0)) {
        std::cerr << "Failed to read MaterialBuffer SSBO at binding 2\n";
        return 1;
    }
    const MaterialGPU exp0 = packExpected(scene.materials[0]);
    if (std::memcmp(&gpu0, &exp0, sizeof(MaterialGPU)) != 0) {
        std::cerr << "Initial MaterialGPU packing mismatch\n";
        return 1;
    }

    const uint32_t rebuildsBefore = pt->GetBVHRebuildCount();
    scene.materials[0].albedo = glm::vec3(0.91f, 0.12f, 0.34f);
    scene.materials[0].roughness = 0.08f;
    scene.materials[0].metallic = 0.15f;
    scene.materials[0].ior = 1.72f;
    scene.materials[0].transmission = 0.25f;
    scene.materials[0].emissionColor = glm::vec3(0.2f, 0.8f, 1.0f);
    scene.materials[0].emissionStrength = 7.25f;
    scene.materials[0].absorptionDensity = 0.5f;
    scene.materials[0].flags = MaterialFlags::DoubleSided | MaterialFlags::AlphaCutout;
    scene.MarkMaterialsDirty();

    pt->SyncScene(scene);
    if (pt->GetBVHRebuildCount() != rebuildsBefore) {
        std::cerr << "Material-only edit unexpectedly triggered BVH rebuild\n";
        return 1;
    }
    if (pt->GetAccumulatedSamples() != 0u) {
        std::cerr << "Material-only edit did not reset accumulation count\n";
        return 1;
    }

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2u, 0u);
    pt->Render(scene.camera, settings);
    MaterialGPU gpu1{};
    if (!readMaterialGPU(gpu1)) {
        std::cerr << "Failed to read updated MaterialBuffer SSBO\n";
        return 1;
    }
    const MaterialGPU exp1 = packExpected(scene.materials[0]);
    if (std::memcmp(&gpu1, &exp1, sizeof(MaterialGPU)) != 0) {
        std::cerr << "Updated MaterialGPU packing mismatch\n";
        return 1;
    }

    return GLCheck::VerifyCleanGLState("P11", {0u, 0u, true, true}) ? 0 : 1;
}

// P13 (F9 + F12): Loaded .obj geometry feeds BVHBuilder producing enclosing SAH binary BVH
int Run_P13() {
    const fs::path modelsDir = ResolveAssetsDir() / "models";
    Scene scene;

    ModelLoadOptions gearOpts;
    gearOpts.rootTranslation = glm::vec3(1.25f, 0.5f, -0.75f);
    gearOpts.rootRotationEulerDeg = glm::vec3(15.0f, 35.0f, -10.0f);
    gearOpts.uniformScale = 0.8f;
    const ModelLoadResult resGear = ModelLoader::LoadObj(scene, modelsDir / "showcase_gear.obj", gearOpts);

    ModelLoadOptions chaliceOpts;
    chaliceOpts.rootTranslation = glm::vec3(-1.1f, -0.25f, 0.4f);
    chaliceOpts.rootRotationEulerDeg = glm::vec3(-10.0f, -20.0f, 5.0f);
    chaliceOpts.uniformScale = 1.15f;
    const ModelLoadResult resChalice = ModelLoader::LoadObj(scene, modelsDir / "showcase_chalice.obj", chaliceOpts);

    if (!resGear.success || !resChalice.success) {
        std::cerr << "Failed to load OBJ assets for P13\n";
        return 1;
    }

    const BVHBuildResult bvh = BVHBuilder::Build(scene);
    if (bvh.totalTriangles == 0u || bvh.nodeCount == 0u || bvh.bvhDepth == 0u) {
        std::cerr << "BVHBuilder returned empty BVH\n";
        return 1;
    }

    const glm::vec3 rootMin(bvh.nodes[0].minLeft);
    const glm::vec3 rootMax(bvh.nodes[0].maxCount);
    for (const TriangleGPU& t : bvh.triangles) {
        const std::array<glm::vec3, 3> pts = {
            glm::vec3(t.v0_u0),
            glm::vec3(t.v1_v0),
            glm::vec3(t.v2_u1)
        };
        for (const glm::vec3& p : pts) {
            if (p.x < rootMin.x - 1e-4f || p.x > rootMax.x + 1e-4f ||
                p.y < rootMin.y - 1e-4f || p.y > rootMax.y + 1e-4f ||
                p.z < rootMin.z - 1e-4f || p.z > rootMax.z + 1e-4f) {
                std::cerr << "Root AABB fails to enclose triangle vertex\n";
                return 1;
            }
        }
    }

    // Verify hierarchy containment + full leaf coverage
    std::vector<uint8_t> covered(bvh.totalTriangles, 0u);
    std::vector<uint32_t> stack{0u};
    while (!stack.empty()) {
        const uint32_t idx = stack.back();
        stack.pop_back();
        const BVHNodeGPU& node = bvh.nodes[idx];
        const uint32_t leftFirst = std::bit_cast<uint32_t>(node.minLeft.w);
        const uint32_t primCount = std::bit_cast<uint32_t>(node.maxCount.w);
        if (primCount > 0u) {
            if (leftFirst + primCount > bvh.totalTriangles) {
                std::cerr << "Leaf primitive range out of bounds\n";
                return 1;
            }
            for (uint32_t i = 0u; i < primCount; ++i) {
                if (covered[leftFirst + i] != 0u) {
                    std::cerr << "Duplicate triangle coverage in BVH leaves\n";
                    return 1;
                }
                covered[leftFirst + i] = 1u;
            }
        } else {
            if (leftFirst + 1u >= bvh.nodeCount) {
                std::cerr << "Child node index out of bounds\n";
                return 1;
            }
            const glm::vec3 pMin(node.minLeft);
            const glm::vec3 pMax(node.maxCount);
            for (uint32_t c = 0u; c < 2u; ++c) {
                const BVHNodeGPU& child = bvh.nodes[leftFirst + c];
                if (child.minLeft.x < pMin.x - 1e-4f || child.minLeft.y < pMin.y - 1e-4f || child.minLeft.z < pMin.z - 1e-4f ||
                    child.maxCount.x > pMax.x + 1e-4f || child.maxCount.y > pMax.y + 1e-4f || child.maxCount.z > pMax.z + 1e-4f) {
                    std::cerr << "Child AABB escapes parent AABB\n";
                    return 1;
                }
                stack.push_back(leftFirst + c);
            }
        }
    }

    for (uint8_t flag : covered) {
        if (flag == 0u) {
            std::cerr << "Uncovered triangle in BVH\n";
            return 1;
        }
    }

    // 256 deterministic ray equivalence check vs brute-force
    const glm::vec3 center = 0.5f * (rootMin + rootMax);
    const glm::vec3 extent = rootMax - rootMin;
    const float radius = std::max(glm::length(extent), 1.0f);
    int hitCount = 0;
    for (int i = 0; i < 256; ++i) {
        const float u = static_cast<float>((i % 16) + 0.5f) / 16.0f * 2.0f - 1.0f;
        const float v = static_cast<float>((i / 16) + 0.5f) / 16.0f * 2.0f - 1.0f;
        const glm::vec3 orig = center + glm::vec3(u * extent.x * 0.45f, v * extent.y * 0.45f, radius);
        const glm::vec3 target = center + glm::vec3(u * extent.x * 0.30f, v * extent.y * 0.30f, 0.0f);
        const glm::vec3 dir = glm::normalize(target - orig);

        float bvhT = 0.0f;
        uint32_t bvhTri = kInvalidGPUIindex;
        const bool bvhHit = CpuTraceBVH(bvh, orig, dir, bvhT, bvhTri);

        float bruteT = std::numeric_limits<float>::max();
        uint32_t bruteTri = kInvalidGPUIindex;
        bool bruteHit = false;
        for (uint32_t ti = 0u; ti < bvh.totalTriangles; ++ti) {
            float tCandidate = 0.0f;
            if (CpuIntersectTri(orig, dir, bvh.triangles[ti], bruteT, tCandidate)) {
                bruteT = tCandidate;
                bruteTri = ti;
                bruteHit = true;
            }
        }

        if (bvhHit != bruteHit) {
            std::cerr << "BVH vs brute-force hit mismatch on ray " << i << "\n";
            return 1;
        }
        if (bvhHit) {
            ++hitCount;
            if (std::abs(bvhT - bruteT) > 1e-4f || bvhTri != bruteTri) {
                std::cerr << "BVH vs brute-force closest hit mismatch on ray " << i << "\n";
                return 1;
            }
        }
    }
    if (hitCount == 0) {
        std::cerr << "Zero rays hit loaded OBJ meshes in P13\n";
        return 1;
    }

    return 0;
}

// P14 (F10 + F11 + F12): Cornell Box & PBR Showcase pack into BVHNodeGPU/TriangleGPU/LightGPU SSBOs with area lights
int Run_P14() {
    auto win = CreateHiddenGL46Window("E2E_PW_P14");
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    auto verifySceneLights = [](const BVHBuildResult& bvh, uint32_t expectedLights, float expectedAreaMin, float expectedAreaMax) -> bool {
        if (bvh.lights.size() != expectedLights) {
            std::cerr << "Expected " << expectedLights << " lights, got " << bvh.lights.size() << "\n";
            return false;
        }
        float totalArea = 0.0f;
        float pdfSum = 0.0f;
        for (uint32_t lid = 0u; lid < static_cast<uint32_t>(bvh.lights.size()); ++lid) {
            const LightGPU& l = bvh.lights[lid];
            totalArea += l.v0_area.w;
            pdfSum += l.emission_pdf.w;
            const uint32_t triIdx = std::bit_cast<uint32_t>(l.edge2_pad.w);
            if (triIdx >= bvh.triangles.size() || bvh.triangles[triIdx].meta.z != lid) {
                std::cerr << "Light " << lid << " triangleIndex/lightID cross-reference mismatch\n";
                return false;
            }
        }
        if (totalArea < expectedAreaMin || totalArea > expectedAreaMax) {
            std::cerr << "Total light area out of expected range: " << totalArea << "\n";
            return false;
        }
        if (std::abs(pdfSum - 1.0f) > 1e-4f) {
            std::cerr << "Light selectionPdf does not sum to 1.0: " << pdfSum << "\n";
            return false;
        }
        return true;
    };

    const fs::path shadersDir = ResolveShadersDir();
    auto pt = PathTracer::Create(64, 64, shadersDir);
    if (!pt || !pt->IsValid()) {
        std::cerr << "PathTracer::Create failed\n";
        return 1;
    }

    // 1. Cornell Box
    Scene cornell;
    if (!BuiltinScenes::LoadCornellBox(cornell)) {
        std::cerr << "LoadCornellBox failed\n";
        return 1;
    }
    const BVHBuildResult bvhCornell = BVHBuilder::Build(cornell);
    if (!verifySceneLights(bvhCornell, 2u, 0.48f, 0.50f)) {
        return 1;
    }
    cornell.camera.SetViewportSize(64, 64);
    pt->SyncScene(cornell);
    if (pt->GetLightCount() != 2u || pt->GetTotalTriangles() == 0u || pt->GetBVHNodeCount() == 0u) {
        std::cerr << "PathTracer::SyncScene Cornell stats mismatch\n";
        return 1;
    }

    // 2. PBR Showcase
    Scene showcase;
    if (!BuiltinScenes::LoadPBRShowcase(showcase, ResolveAssetsDir())) {
        std::cerr << "LoadPBRShowcase failed\n";
        return 1;
    }
    const BVHBuildResult bvhShowcase = BVHBuilder::Build(showcase);
    if (bvhShowcase.totalTriangles <= 10000u) {
        std::cerr << "Expected >10000 tris in PBR Showcase, got " << bvhShowcase.totalTriangles << "\n";
        return 1;
    }
    if (!verifySceneLights(bvhShowcase, 4u, 1.0f, 100.0f)) {
        return 1;
    }
    showcase.camera.SetViewportSize(64, 64);
    pt->SyncScene(showcase);
    if (pt->GetLightCount() != 4u || pt->GetTotalTriangles() != bvhShowcase.totalTriangles) {
        std::cerr << "PathTracer::SyncScene Showcase stats mismatch\n";
        return 1;
    }

    PathTracerSettings settings;
    settings.enableDenoiser = false;
    pt->Render(showcase.camera, settings);

    return GLCheck::VerifyCleanGLState("P14", {0u, 0u, true, true}) ? 0 : 1;
}

// P15 (F8 + F12 + F13): Mirror, glass (IOR 1.5), and rough dielectric spheres yield distinct pixel distributions
int Run_P15() {
    auto win = CreateHiddenGL46Window("E2E_PW_P15");
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    constexpr int W = 128;
    constexpr int H = 128;

    Scene cornell;
    if (!BuiltinScenes::LoadCornellBox(cornell)) {
        std::cerr << "LoadCornellBox failed\n";
        return 1;
    }
    cornell.camera.SetViewportSize(W, H);

    auto pt = PathTracer::Create(W, H, ResolveShadersDir());
    if (!pt || !pt->IsValid()) {
        std::cerr << "PathTracer::Create failed\n";
        return 1;
    }
    pt->SyncScene(cornell);

    PathTracerSettings settings;
    settings.maxBounces = 8u;
    settings.samplesPerFrame = 4u;
    settings.enableDenoiser = false;

    for (int f = 0; f < 4; ++f) {
        pt->Render(cornell.camera, settings);
    }

    const std::vector<float> hdr = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), W, H);
    if (!ValidateFiniteNonZeroRGBA(hdr)) {
        std::cerr << "P15 HDR render invalid/all-zero\n";
        return 1;
    }

    const glm::mat4 vp = cornell.camera.GetProjection() * cornell.camera.GetView();
    auto sampleSphereROI = [&](const glm::vec3& center) -> std::array<float, 3> {
        const glm::vec4 clip = vp * glm::vec4(center, 1.0f);
        const glm::vec3 ndc = glm::vec3(clip) / clip.w;
        const int cx = std::clamp(static_cast<int>((ndc.x * 0.5f + 0.5f) * static_cast<float>(W)), 4, W - 5);
        const int cy = std::clamp(static_cast<int>((ndc.y * 0.5f + 0.5f) * static_cast<float>(H)), 4, H - 5);

        std::array<double, 3> sum{0.0, 0.0, 0.0};
        int count = 0;
        for (int dy = -3; dy <= 3; ++dy) {
            for (int dx = -3; dx <= 3; ++dx) {
                const size_t idx = (static_cast<size_t>(cy + dy) * static_cast<size_t>(W) + static_cast<size_t>(cx + dx)) * 4u;
                sum[0] += std::min(hdr[idx + 0u], 4.0f);
                sum[1] += std::min(hdr[idx + 1u], 4.0f);
                sum[2] += std::min(hdr[idx + 2u], 4.0f);
                ++count;
            }
        }
        return {
            static_cast<float>(sum[0] / count),
            static_cast<float>(sum[1] / count),
            static_cast<float>(sum[2] / count)
        };
    };

    const auto mirrorMean = sampleSphereROI({-0.50f, 0.30f, -0.20f});
    const auto glassMean  = sampleSphereROI({ 0.00f, 0.30f,  0.28f});
    const auto roughMean  = sampleSphereROI({ 0.50f, 0.30f, -0.20f});

    auto roiLuma = [](const std::array<float, 3>& c) {
        return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
    };
    auto roiMAE = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return (std::abs(a[0] - b[0]) + std::abs(a[1] - b[1]) + std::abs(a[2] - b[2])) / 3.0f;
    };

    if (roiLuma(mirrorMean) <= 0.01f || roiLuma(glassMean) <= 0.01f || roiLuma(roughMean) <= 0.01f) {
        std::cerr << "One or more sphere ROIs rendered near-black\n";
        return 1;
    }

    const float diffMG = roiMAE(mirrorMean, glassMean);
    const float diffMR = roiMAE(mirrorMean, roughMean);
    const float diffGR = roiMAE(glassMean, roughMean);
    if (diffMG <= 0.03f || diffMR <= 0.03f || diffGR <= 0.03f) {
        std::cerr << "Sphere ROI distributions too similar: MG=" << diffMG
                  << " MR=" << diffMR << " GR=" << diffGR << "\n";
        return 1;
    }

    if (roughMean[2] <= roughMean[0]) {
        std::cerr << "Rough blue dielectric sphere did not exhibit B > R dominance\n";
        return 1;
    }

    return GLCheck::VerifyCleanGLState("P15", {0u, 0u, true, true}) ? 0 : 1;
}

// P16 (F7 + F13 + F14): Camera transform change resets sampleCount = 0 and diverges rendered output
int Run_P16() {
    auto win = CreateHiddenGL46Window("E2E_PW_P16");
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    constexpr int W = 96;
    constexpr int H = 96;

    Scene cornell;
    if (!BuiltinScenes::LoadCornellBox(cornell)) {
        std::cerr << "LoadCornellBox failed\n";
        return 1;
    }
    cornell.camera.SetViewportSize(W, H);

    auto pt = PathTracer::Create(W, H, ResolveShadersDir());
    if (!pt || !pt->IsValid()) {
        std::cerr << "PathTracer::Create failed\n";
        return 1;
    }
    pt->SyncScene(cornell);

    PathTracerSettings settings;
    settings.samplesPerFrame = 1u;
    settings.enableDenoiser = false;

    for (int f = 0; f < 8; ++f) {
        pt->Render(cornell.camera, settings);
    }
    if (pt->GetAccumulatedSamples() != 8u) {
        std::cerr << "Expected accumulatedSamples == 8, got " << pt->GetAccumulatedSamples() << "\n";
        return 1;
    }
    const std::vector<float> bufA = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), W, H);

    cornell.camera.SetPosition({0.45f, 1.25f, 3.20f});
    pt->SyncScene(cornell);
    if (pt->GetAccumulatedSamples() != 0u) {
        std::cerr << "Expected accumulatedSamples == 0 after camera move, got " << pt->GetAccumulatedSamples() << "\n";
        return 1;
    }

    pt->Render(cornell.camera, settings);
    if (pt->GetAccumulatedSamples() != 1u) {
        std::cerr << "Expected accumulatedSamples == 1 after 1 frame post-move, got " << pt->GetAccumulatedSamples() << "\n";
        return 1;
    }
    const std::vector<float> bufB = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), W, H);

    double sumAbs = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < bufA.size(); i += 4u) {
        for (size_t c = 0; c < 3u; ++c) {
            const float a = std::min(bufA[i + c], 2.0f);
            const float b = std::min(bufB[i + c], 2.0f);
            sumAbs += std::abs(a - b);
            ++count;
        }
    }
    const double mae = sumAbs / static_cast<double>(std::max<size_t>(count, 1u));
    if (mae <= 0.02) {
        std::cerr << "Camera move output did not diverge enough: mae=" << mae << "\n";
        return 1;
    }

    return GLCheck::VerifyCleanGLState("P16", {0u, 0u, true, true}) ? 0 : 1;
}

// P17 (F13 + F14): Increasing samples/frame & frame count monotonically reduces spatial noise
int Run_P17(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_PW_P17");
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    constexpr int W = 128;
    constexpr int H = 128;

    Scene cornell;
    if (!BuiltinScenes::LoadCornellBox(cornell)) {
        std::cerr << "LoadCornellBox failed\n";
        return 1;
    }
    cornell.camera.SetViewportSize(W, H);

    auto pt = PathTracer::Create(W, H, ResolveShadersDir());
    if (!pt || !pt->IsValid()) {
        std::cerr << "PathTracer::Create failed\n";
        return 1;
    }
    pt->SyncScene(cornell);

    PathTracerSettings lowSettings;
    lowSettings.maxBounces = 8u;
    lowSettings.samplesPerFrame = 1u;
    lowSettings.enableDenoiser = false;
    pt->Render(cornell.camera, lowSettings);
    if (pt->GetAccumulatedSamples() != 1u) {
        std::cerr << "Expected 1 sample for low-spp render\n";
        return 1;
    }
    const std::vector<float> imgLow = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), W, H);

    pt->ResetAccumulation();
    PathTracerSettings highSettings = lowSettings;
    highSettings.samplesPerFrame = 4u;
    for (int f = 0; f < 8; ++f) {
        pt->Render(cornell.camera, highSettings);
    }
    if (pt->GetAccumulatedSamples() != 32u) {
        std::cerr << "Expected 32 samples for high-spp render, got " << pt->GetAccumulatedSamples() << "\n";
        return 1;
    }
    const std::vector<float> imgHigh = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), W, H);

    if (!ValidateFiniteNonZeroRGBA(imgLow) || !ValidateFiniteNonZeroRGBA(imgHigh)) {
        std::cerr << "P17 rendered HDR buffers contain NaN/Inf or all-zero\n";
        return 1;
    }

    if (!args.outA.empty() && !args.outB.empty()) {
        if (!WritePFM_RGBA32F_AsRGB(args.outA, W, H, imgLow) ||
            !WritePFM_RGBA32F_AsRGB(args.outB, W, H, imgHigh)) {
            std::cerr << "Failed to write P17 PFM outputs\n";
            return 1;
        }
    }

    return GLCheck::VerifyCleanGLState("P17", {0u, 0u, true, true}) ? 0 : 1;
}

// P18 (F14 + F15): RGBA32F accumulation + G-buffers feed 3-pass ATrousDenoiser
int Run_P18(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_PW_P18");
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    constexpr int W = 128;
    constexpr int H = 128;

    Scene cornell;
    if (!BuiltinScenes::LoadCornellBox(cornell)) {
        std::cerr << "LoadCornellBox failed\n";
        return 1;
    }
    cornell.camera.SetViewportSize(W, H);

    auto pt = PathTracer::Create(W, H, ResolveShadersDir());
    if (!pt || !pt->IsValid()) {
        std::cerr << "PathTracer::Create failed\n";
        return 1;
    }
    pt->SyncScene(cornell);

    PathTracerSettings settings;
    settings.maxBounces = 8u;
    settings.samplesPerFrame = 1u;
    settings.enableDenoiser = true;
    pt->Render(cornell.camera, settings);

    const std::vector<float> rawHdr = E2E::ReadTextureRGBA32F(pt->GetHDRTexture().GetID(), W, H);
    const std::vector<float> denoised = E2E::ReadTextureRGBA32F(pt->GetDenoisedTexture().GetID(), W, H);

    if (!ValidateFiniteNonZeroRGBA(rawHdr) || !ValidateFiniteNonZeroRGBA(denoised)) {
        std::cerr << "P18 raw/denoised buffers contain NaN/Inf or all-zero\n";
        return 1;
    }

    if (!args.outA.empty() && !args.outB.empty()) {
        if (!WritePFM_RGBA32F_AsRGB(args.outA, W, H, rawHdr) ||
            !WritePFM_RGBA32F_AsRGB(args.outB, W, H, denoised)) {
            std::cerr << "Failed to write P18 PFM outputs\n";
            return 1;
        }
    }

    return GLCheck::VerifyCleanGLState("P18", {0u, 0u, true, true}) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const CliArgs args = ParseArgs(argc, argv);
    if (args.caseId == "P06") return Run_P06();
    if (args.caseId == "P11") return Run_P11();
    if (args.caseId == "P13") return Run_P13();
    if (args.caseId == "P14") return Run_P14();
    if (args.caseId == "P15") return Run_P15();
    if (args.caseId == "P16") return Run_P16();
    if (args.caseId == "P17") return Run_P17(args);
    if (args.caseId == "P18") return Run_P18(args);

    std::cerr << "Unknown --case argument: '" << args.caseId << "'\n";
    return 2;
}
