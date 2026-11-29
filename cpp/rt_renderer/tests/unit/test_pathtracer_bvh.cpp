#include "TestHarness.h"

#include "pathtracer/BVHBuilder.h"
#include "pathtracer/GPUStructs.h"
#include "scene/BuiltinScenes.h"
#include "scene/Mesh.h"
#include "scene/Scene.h"

#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace RealityTransformer;

namespace {

struct CpuHit {
    bool hit = false;
    float t = std::numeric_limits<float>::max();
    uint32_t triIdx = kInvalidGPUIndex;
    uint32_t materialID = kInvalidGPUIndex;
    uint32_t objectID = 0;
};

bool IntersectTriCpu(
    const glm::vec3& origin,
    const glm::vec3& dir,
    float tMin,
    float tMax,
    const TriangleGPU& tri,
    float& outT)
{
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
    const glm::vec3 tvec = origin - v0;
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
    if (t < tMin || t > tMax) {
        return false;
    }
    outT = t;
    return true;
}

bool IntersectAABBCpu(
    const glm::vec3& origin,
    const glm::vec3& dir,
    const glm::vec3& invDir,
    const glm::vec3& bmin,
    const glm::vec3& bmax,
    float tMax,
    float& tEnter)
{
    constexpr float eps = 1e-12f;
    float tMinAxis = 0.0f;
    float tMaxAxis = tMax;
    for (int a = 0; a < 3; ++a) {
        if (std::abs(dir[a]) <= eps) {
            if (origin[a] < bmin[a] || origin[a] > bmax[a]) {
                tEnter = 0.0f;
                return false;
            }
        } else {
            const float t0 = (bmin[a] - origin[a]) * invDir[a];
            const float t1 = (bmax[a] - origin[a]) * invDir[a];
            tMinAxis = std::max(tMinAxis, std::min(t0, t1));
            tMaxAxis = std::min(tMaxAxis, std::max(t0, t1));
        }
    }
    tEnter = tMinAxis;
    return tMinAxis <= tMaxAxis;
}

CpuHit TraceBruteForce(
    const BVHBuildResult& bvh,
    const glm::vec3& origin,
    const glm::vec3& dir,
    float tMin = 1e-4f,
    float tMax = 1e30f)
{
    CpuHit best;
    best.t = tMax;
    for (uint32_t i = 0; i < bvh.totalTriangles; ++i) {
        float tHit = 0.0f;
        if (IntersectTriCpu(origin, dir, tMin, best.t, bvh.triangles[i], tHit)) {
            best.hit = true;
            best.t = tHit;
            best.triIdx = i;
            best.materialID = bvh.triangles[i].meta.x;
            best.objectID = bvh.triangles[i].meta.y;
        }
    }
    return best;
}

CpuHit TraceBVHCpu(
    const BVHBuildResult& bvh,
    const glm::vec3& origin,
    const glm::vec3& dir,
    float tMin = 1e-4f,
    float tMax = 1e30f)
{
    CpuHit best;
    best.t = tMax;
    if (bvh.nodes.empty() || bvh.triangles.empty()) {
        return best;
    }

    const auto safeInv = [](float d) {
        constexpr float eps = 1e-12f;
        return (std::abs(d) > eps) ? (1.0f / d) : 0.0f;
    };
    const glm::vec3 invDir(safeInv(dir.x), safeInv(dir.y), safeInv(dir.z));

    float rootEnter = 0.0f;
    if (!IntersectAABBCpu(
            origin,
            dir,
            invDir,
            glm::vec3(bvh.nodes[0].minLeft),
            glm::vec3(bvh.nodes[0].maxCount),
            best.t,
            rootEnter)) {
        return best;
    }

    uint32_t stack[64]{};
    int sp = 0;
    uint32_t cur = 0;

    while (true) {
        const BVHNodeGPU& node = bvh.nodes[cur];
        const uint32_t leftFirst = std::bit_cast<uint32_t>(node.minLeft.w);
        const uint32_t primCount = std::bit_cast<uint32_t>(node.maxCount.w);

        if (primCount > 0u) {
            for (uint32_t i = 0; i < primCount; ++i) {
                const uint32_t triIdx = leftFirst + i;
                float tHit = 0.0f;
                if (IntersectTriCpu(origin, dir, tMin, best.t, bvh.triangles[triIdx], tHit)) {
                    best.hit = true;
                    best.t = tHit;
                    best.triIdx = triIdx;
                    best.materialID = bvh.triangles[triIdx].meta.x;
                    best.objectID = bvh.triangles[triIdx].meta.y;
                }
            }
            if (sp == 0) {
                break;
            }
            cur = stack[--sp];
        } else {
            const uint32_t leftIdx = leftFirst;
            const uint32_t rightIdx = leftFirst + 1u;
            float tL = 0.0f;
            float tR = 0.0f;
            const bool hitL = IntersectAABBCpu(
                origin,
                dir,
                invDir,
                glm::vec3(bvh.nodes[leftIdx].minLeft),
                glm::vec3(bvh.nodes[leftIdx].maxCount),
                best.t,
                tL);
            const bool hitR = IntersectAABBCpu(
                origin,
                dir,
                invDir,
                glm::vec3(bvh.nodes[rightIdx].minLeft),
                glm::vec3(bvh.nodes[rightIdx].maxCount),
                best.t,
                tR);

            if (hitL && hitR) {
                const uint32_t nearIdx = (tL <= tR) ? leftIdx : rightIdx;
                const uint32_t farIdx = (tL <= tR) ? rightIdx : leftIdx;
                stack[sp++] = farIdx;
                cur = nearIdx;
            } else if (hitL) {
                cur = leftIdx;
            } else if (hitR) {
                cur = rightIdx;
            } else {
                if (sp == 0) {
                    break;
                }
                cur = stack[--sp];
            }
        }
    }
    return best;
}

void VerifyBVHStructure(Test::TestContext& rt_ctx, const BVHBuildResult& bvh, uint32_t maxLeafSize) {
    RT_EXPECT_TRUE(bvh.totalTriangles > 0u);
    RT_EXPECT_TRUE(bvh.nodeCount > 0u);
    RT_EXPECT_TRUE(bvh.bvhDepth > 0u && bvh.bvhDepth <= 64u);
    RT_EXPECT_EQ(bvh.triangles.size(), static_cast<size_t>(bvh.totalTriangles));
    RT_EXPECT_EQ(bvh.nodes.size(), static_cast<size_t>(bvh.nodeCount));

    std::vector<uint8_t> covered(bvh.totalTriangles, 0u);
    for (uint32_t nIdx = 0; nIdx < bvh.nodeCount; ++nIdx) {
        const BVHNodeGPU& node = bvh.nodes[nIdx];
        const uint32_t leftFirst = std::bit_cast<uint32_t>(node.minLeft.w);
        const uint32_t primCount = std::bit_cast<uint32_t>(node.maxCount.w);

        RT_EXPECT_TRUE(node.minLeft.x <= node.maxCount.x);
        RT_EXPECT_TRUE(node.minLeft.y <= node.maxCount.y);
        RT_EXPECT_TRUE(node.minLeft.z <= node.maxCount.z);

        if (primCount > 0u) {
            RT_EXPECT_TRUE(primCount <= maxLeafSize || bvh.bvhDepth == 64u);
            RT_EXPECT_TRUE(leftFirst + primCount <= bvh.totalTriangles);
            for (uint32_t i = 0; i < primCount; ++i) {
                ++covered[leftFirst + i];
            }
        } else {
            RT_EXPECT_TRUE(leftFirst + 1u < bvh.nodeCount);
            const BVHNodeGPU& left = bvh.nodes[leftFirst];
            const BVHNodeGPU& right = bvh.nodes[leftFirst + 1u];
            for (int a = 0; a < 3; ++a) {
                RT_EXPECT_TRUE(node.minLeft[a] <= left.minLeft[a] + 1e-5f);
                RT_EXPECT_TRUE(node.maxCount[a] >= left.maxCount[a] - 1e-5f);
                RT_EXPECT_TRUE(node.minLeft[a] <= right.minLeft[a] + 1e-5f);
                RT_EXPECT_TRUE(node.maxCount[a] >= right.maxCount[a] - 1e-5f);
            }
        }
    }

    for (uint8_t c : covered) {
        RT_EXPECT_EQ(c, uint8_t{ 1 });
    }
}

Mesh MakeSingleTriangleMesh(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
    Mesh mesh;
    const glm::vec3 n = glm::normalize(glm::cross(b - a, c - a));
    mesh.vertices = {
        { a, n, { 0.0f, 0.0f } },
        { b, n, { 1.0f, 0.0f } },
        { c, n, { 0.0f, 1.0f } }
    };
    mesh.indices = { 0u, 1u, 2u };
    mesh.ComputeBounds();
    return mesh;
}

} // namespace

RT_TEST_CASE(BVHBuilder_CornellBoxRayIntersectionMatchesBruteForce) {
    Scene scene;
    RT_EXPECT_TRUE(BuiltinScenes::LoadCornellBox(scene));

    BVHBuildSettings settings;
    const BVHBuildResult bvh = BVHBuilder::Build(scene, settings);
    VerifyBVHStructure(rt_ctx, bvh, settings.maxLeafSize);

    scene.camera.SetViewportSize(64, 64);
    const glm::mat4 invView = scene.camera.GetInvView();
    const glm::mat4 invProj = scene.camera.GetInvProjection();
    const glm::vec3 camPos = scene.camera.GetPosition();

    uint32_t testedRays = 0;
    // 32x32 camera grid = 1024 rays
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            const float nx = ((static_cast<float>(x) + 0.5f) / 32.0f) * 2.0f - 1.0f;
            const float ny = ((static_cast<float>(y) + 0.5f) / 32.0f) * 2.0f - 1.0f;
            glm::vec4 vp = invProj * glm::vec4(nx, ny, -1.0f, 1.0f);
            vp /= vp.w;
            const glm::vec3 dir = glm::normalize(glm::vec3(invView * glm::vec4(glm::normalize(glm::vec3(vp)), 0.0f)));

            const CpuHit ref = TraceBruteForce(bvh, camPos, dir);
            const CpuHit got = TraceBVHCpu(bvh, camPos, dir);
            RT_EXPECT_EQ(got.hit, ref.hit);
            if (ref.hit) {
                RT_EXPECT_TRUE(std::abs(got.t - ref.t) < 1e-4f);
                RT_EXPECT_EQ(got.triIdx, ref.triIdx);
                RT_EXPECT_EQ(got.materialID, ref.materialID);
                RT_EXPECT_EQ(got.objectID, ref.objectID);
            }
            ++testedRays;
        }
    }

    // Additional axis-parallel & grazing rays against coplanar walls
    const std::vector<std::pair<glm::vec3, glm::vec3>> extraRays = {
        { { 0.0f, 1.0f, 0.0f }, { 1.0f, 0.0f, 0.0f } },
        { { 0.0f, 1.0f, 0.0f }, { -1.0f, 0.0f, 0.0f } },
        { { 0.0f, 1.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } },
        { { 0.0f, 1.0f, 0.0f }, { 0.0f, -1.0f, 0.0f } },
        { { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, -1.0f } },
        { { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f } },
        { { -0.99f, 0.01f, 0.0f }, { 0.0f, 0.0f, -1.0f } },
        { { 0.99f, 1.99f, 0.0f }, { 0.0f, 0.0f, -1.0f } }
    };
    for (const auto& [orig, dir] : extraRays) {
        const CpuHit ref = TraceBruteForce(bvh, orig, dir);
        const CpuHit got = TraceBVHCpu(bvh, orig, dir);
        RT_EXPECT_EQ(got.hit, ref.hit);
        if (ref.hit) {
            RT_EXPECT_TRUE(std::abs(got.t - ref.t) < 1e-4f);
            RT_EXPECT_EQ(got.triIdx, ref.triIdx);
        }
        ++testedRays;
    }

    RT_EXPECT_TRUE(testedRays >= 1032u);
}

RT_TEST_CASE(BVHBuilder_CornellBoxAndShowcaseLightsAndNormals) {
    {
        Scene cornell;
        RT_EXPECT_TRUE(BuiltinScenes::LoadCornellBox(cornell));
        const BVHBuildResult bvh = BVHBuilder::Build(cornell);

        RT_EXPECT_EQ(bvh.lights.size(), size_t{ 2 });
        float totalArea = 0.0f;
        float pdfSum = 0.0f;
        for (const LightGPU& l : bvh.lights) {
            totalArea += l.v0_area.w;
            pdfSum += l.emission_pdf.w;
            const glm::vec3 n = glm::normalize(glm::cross(glm::vec3(l.edge1_type), glm::vec3(l.edge2_pad)));
            RT_EXPECT_TRUE(n.y < -0.99f);
            RT_EXPECT_TRUE(std::abs(l.emission_pdf.x - 14.0f) < 1e-3f);
            RT_EXPECT_TRUE(std::abs(l.emission_pdf.y - 12.88f) < 1e-3f);
            RT_EXPECT_TRUE(std::abs(l.emission_pdf.z - 10.92f) < 1e-3f);
        }
        RT_EXPECT_TRUE(std::abs(totalArea - 0.49f) < 1e-3f);
        RT_EXPECT_TRUE(std::abs(pdfSum - 1.0f) < 1e-4f);

        uint32_t emissiveTriCount = 0;
        for (const TriangleGPU& t : bvh.triangles) {
            if (t.meta.z != kInvalidGPUIndex) {
                ++emissiveTriCount;
            }
            const glm::vec3 gn = glm::normalize(glm::cross(
                glm::vec3(t.v1_v0) - glm::vec3(t.v0_u0),
                glm::vec3(t.v2_u1) - glm::vec3(t.v0_u0)));
            RT_EXPECT_TRUE(glm::dot(gn, glm::vec3(t.n0_v1)) > 0.0f);
        }
        RT_EXPECT_EQ(emissiveTriCount, uint32_t{ 2 });
    }

    {
        Scene showcase;
        RT_EXPECT_TRUE(BuiltinScenes::LoadPBRShowcase(showcase));
        const BVHBuildResult bvh = BVHBuilder::Build(showcase);
        VerifyBVHStructure(rt_ctx, bvh, 4u);

        RT_EXPECT_EQ(bvh.lights.size(), size_t{ 4 });
        float pdfSum = 0.0f;
        for (const LightGPU& l : bvh.lights) {
            RT_EXPECT_TRUE(l.v0_area.w > 0.0f);
            pdfSum += l.emission_pdf.w;
        }
        RT_EXPECT_TRUE(std::abs(pdfSum - 1.0f) < 1e-4f);

        showcase.camera.SetViewportSize(32, 32);
        const glm::mat4 invView = showcase.camera.GetInvView();
        const glm::mat4 invProj = showcase.camera.GetInvProjection();
        const glm::vec3 camPos = showcase.camera.GetPosition();

        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                const float nx = ((static_cast<float>(x) + 0.5f) / 8.0f) * 2.0f - 1.0f;
                const float ny = ((static_cast<float>(y) + 0.5f) / 8.0f) * 2.0f - 1.0f;
                glm::vec4 vp = invProj * glm::vec4(nx, ny, -1.0f, 1.0f);
                vp /= vp.w;
                const glm::vec3 dir = glm::normalize(glm::vec3(invView * glm::vec4(glm::normalize(glm::vec3(vp)), 0.0f)));
                const CpuHit ref = TraceBruteForce(bvh, camPos, dir);
                const CpuHit got = TraceBVHCpu(bvh, camPos, dir);
                RT_EXPECT_EQ(got.hit, ref.hit);
                if (ref.hit) {
                    RT_EXPECT_TRUE(std::abs(got.t - ref.t) < 1e-4f);
                    RT_EXPECT_EQ(got.triIdx, ref.triIdx);
                }
            }
        }
    }
}

RT_TEST_CASE(BVHBuilder_EdgeCasesEmptyZeroLightsSingleAndCoplanar) {
    // Empty scene
    {
        Scene emptyScene;
        const BVHBuildResult bvh = BVHBuilder::Build(emptyScene);
        RT_EXPECT_EQ(bvh.totalTriangles, uint32_t{ 0 });
        RT_EXPECT_EQ(bvh.nodeCount, uint32_t{ 0 });
        RT_EXPECT_EQ(bvh.bvhDepth, uint32_t{ 0 });
        RT_EXPECT_TRUE(bvh.nodes.empty());
        RT_EXPECT_TRUE(bvh.triangles.empty());
        RT_EXPECT_TRUE(bvh.lights.empty());
    }

    // Single non-emissive triangle + invalid/hidden/degenerate entities
    {
        Scene scene;
        const uint32_t matIdx = scene.AddMaterial(Material{});

        Mesh single = MakeSingleTriangleMesh({ -1.0f, 0.0f, -1.0f }, { 1.0f, 0.0f, -1.0f }, { 0.0f, 1.0f, -1.0f });
        const uint32_t singleMeshIdx = scene.AddMesh(std::move(single));
        scene.CreateEntity("ValidSingle", static_cast<int32_t>(singleMeshIdx), static_cast<int32_t>(matIdx));

        const uint32_t hiddenEnt = scene.CreateEntity("Hidden", static_cast<int32_t>(singleMeshIdx), static_cast<int32_t>(matIdx));
        scene.entities[hiddenEnt].visible = false;

        scene.CreateEntity("BadMesh", 999, static_cast<int32_t>(matIdx));
        scene.CreateEntity("BadMat", static_cast<int32_t>(singleMeshIdx), 999);

        Mesh degenMesh = MakeSingleTriangleMesh({ 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 2.0f, 0.0f, 0.0f });
        degenMesh.vertices[2].position = { 2.0f, 0.0f, 0.0f };
        const uint32_t degenMeshIdx = scene.AddMesh(std::move(degenMesh));
        scene.CreateEntity("Degenerate", static_cast<int32_t>(degenMeshIdx), static_cast<int32_t>(matIdx));

        const BVHBuildResult bvh = BVHBuilder::Build(scene);
        RT_EXPECT_EQ(bvh.totalTriangles, uint32_t{ 1 });
        RT_EXPECT_EQ(bvh.nodeCount, uint32_t{ 1 });
        RT_EXPECT_EQ(bvh.bvhDepth, uint32_t{ 1 });
        RT_EXPECT_TRUE(bvh.lights.empty());
        RT_EXPECT_EQ(bvh.triangles[0].meta.z, kInvalidGPUIndex);
        RT_EXPECT_EQ(bvh.skippedEntities, uint32_t{ 2 });
        RT_EXPECT_EQ(bvh.skippedDegenerateTriangles, uint32_t{ 1 });

        const CpuHit hit = TraceBVHCpu(bvh, { 0.0f, 0.25f, 1.0f }, { 0.0f, 0.0f, -1.0f });
        RT_EXPECT_TRUE(hit.hit);
        RT_EXPECT_TRUE(std::abs(hit.t - 2.0f) < 1e-4f);
    }

    // Coplanar + coincident centroid triangles
    {
        Scene scene;
        const uint32_t matIdx = scene.AddMaterial(Material{});
        Mesh mesh;
        for (int i = 0; i < 64; ++i) {
            const float angle = static_cast<float>(i) * 0.1f;
            const float dx = std::cos(angle) * 0.5f;
            const float dz = std::sin(angle) * 0.5f;
            const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
            mesh.vertices.push_back({ { -dx, 0.0f, -dz }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f } });
            mesh.vertices.push_back({ { dx, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 1.0f, 0.0f } });
            mesh.vertices.push_back({ { 0.0f, 0.0f, dz }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 1.0f } });
            mesh.indices.push_back(base + 0u);
            mesh.indices.push_back(base + 1u);
            mesh.indices.push_back(base + 2u);
        }
        const uint32_t meshIdx = scene.AddMesh(std::move(mesh));
        scene.CreateEntity("Coincident", static_cast<int32_t>(meshIdx), static_cast<int32_t>(matIdx));

        const BVHBuildResult bvh = BVHBuilder::Build(scene);
        VerifyBVHStructure(rt_ctx, bvh, 4u);

        const CpuHit ref = TraceBruteForce(bvh, { 0.05f, 2.0f, 0.05f }, { 0.0f, -1.0f, 0.0f });
        const CpuHit got = TraceBVHCpu(bvh, { 0.05f, 2.0f, 0.05f }, { 0.0f, -1.0f, 0.0f });
        RT_EXPECT_EQ(got.hit, ref.hit);
        RT_EXPECT_TRUE(got.hit);
        RT_EXPECT_TRUE(std::abs(got.t - ref.t) < 1e-4f);
    }
}

RT_TEST_CASE(BVHBuilder_NegativeScaleWindingFlipAndHierarchyPropagation) {
    Scene scene;
    const uint32_t matIdx = scene.AddMaterial(Material{});
    Mesh tri = MakeSingleTriangleMesh(
        { 0.0f, 0.0f, 0.0f },
        { 1.0f, 0.0f, 0.0f },
        { 0.0f, 1.0f, 0.0f });
    const uint32_t triMeshIdx = scene.AddMesh(std::move(tri));

    const uint32_t parentIdx = scene.CreateEntity("Parent");
    const uint32_t childNegIdx = scene.CreateEntity("ChildNegDet", static_cast<int32_t>(triMeshIdx), static_cast<int32_t>(matIdx));
    const uint32_t childPosIdx = scene.CreateEntity("ChildPosDet", static_cast<int32_t>(triMeshIdx), static_cast<int32_t>(matIdx));

    RT_EXPECT_TRUE(scene.SetEntityParent(childNegIdx, static_cast<int32_t>(parentIdx)));
    RT_EXPECT_TRUE(scene.SetEntityParent(childPosIdx, static_cast<int32_t>(parentIdx)));

    scene.entities[childNegIdx].transform.SetScale({ -1.0f, 1.0f, 1.0f });
    scene.entities[childPosIdx].transform.SetScale({ -2.0f, 3.0f, -1.0f });
    scene.entities[childPosIdx].transform.SetPosition({ 5.0f, 0.0f, 0.0f });

    // Mutate parent AFTER setting children, without calling UpdateTransforms() manually
    scene.entities[parentIdx].transform.SetPosition({ 0.0f, 2.0f, -3.0f });

    const BVHBuildResult bvh = BVHBuilder::Build(scene);
    RT_EXPECT_EQ(bvh.totalTriangles, uint32_t{ 2 });

    for (const TriangleGPU& t : bvh.triangles) {
        const glm::vec3 v0(t.v0_u0);
        const glm::vec3 v1(t.v1_v0);
        const glm::vec3 v2(t.v2_u1);
        const glm::vec3 geomN = glm::normalize(glm::cross(v1 - v0, v2 - v0));
        RT_EXPECT_TRUE(glm::dot(geomN, glm::vec3(t.n0_v1)) > 0.99f);
        RT_EXPECT_TRUE(glm::dot(geomN, glm::vec3(t.n1_u2)) > 0.99f);
        RT_EXPECT_TRUE(glm::dot(geomN, glm::vec3(t.n2_v2)) > 0.99f);

        // Parent translation (0, +2, -3) must be propagated to both children
        RT_EXPECT_TRUE(std::abs(v0.y - 2.0f) < 1e-4f);
        RT_EXPECT_TRUE(std::abs(v0.z - (-3.0f)) < 1e-4f);
    }

    const CpuHit hitA = TraceBVHCpu(bvh, { -0.25f, 2.25f, 0.0f }, { 0.0f, 0.0f, -1.0f });
    RT_EXPECT_TRUE(hitA.hit);
    RT_EXPECT_TRUE(std::abs(hitA.t - 3.0f) < 1e-4f);

    const CpuHit hitB = TraceBVHCpu(bvh, { 4.5f, 2.5f, 0.0f }, { 0.0f, 0.0f, -1.0f });
    RT_EXPECT_TRUE(hitB.hit);
    RT_EXPECT_TRUE(std::abs(hitB.t - 3.0f) < 1e-4f);
}
