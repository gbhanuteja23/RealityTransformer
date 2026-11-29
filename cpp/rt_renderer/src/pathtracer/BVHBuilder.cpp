#include "pathtracer/BVHBuilder.h"

#include "core/Logger.h"

#include <glm/geometric.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace RealityTransformer {

namespace {

struct TriAABB {
    glm::vec3 min{ std::numeric_limits<float>::max() };
    glm::vec3 max{ std::numeric_limits<float>::lowest() };

    void Expand(const glm::vec3& p) noexcept {
        min = glm::min(min, p);
        max = glm::max(max, p);
    }

    void Expand(const TriAABB& other) noexcept {
        if (!other.IsValid()) {
            return;
        }
        min = glm::min(min, other.min);
        max = glm::max(max, other.max);
    }

    bool IsValid() const noexcept {
        return min.x <= max.x && min.y <= max.y && min.z <= max.z;
    }

    float HalfArea() const noexcept {
        if (!IsValid()) {
            return 0.0f;
        }
        const glm::vec3 e = glm::max(max - min, glm::vec3(0.0f));
        return e.x * e.y + e.y * e.z + e.z * e.x;
    }
};

struct TriBuildData {
    TriAABB bounds;
    glm::vec3 centroid{ 0.0f };
};

bool IsFiniteVec3(const glm::vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool IsFiniteVec2(const glm::vec2& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

glm::vec3 SafeNormalizeNormal(const glm::vec3& n, const glm::vec3& fallback) noexcept {
    if (!IsFiniteVec3(n)) {
        return fallback;
    }
    const float lenSq = glm::dot(n, n);
    if (!std::isfinite(lenSq) || lenSq <= 1e-16f) {
        return fallback;
    }
    return n / std::sqrt(lenSq);
}

struct BVHBuildContext {
    const std::vector<TriBuildData>& triData;
    std::vector<uint32_t>& triIndices;
    std::vector<BVHNodeGPU>& nodes;
    uint32_t sahBins = 16u;
    uint32_t maxLeafSize = 4u;
    uint32_t maxDepth = 64u;
    uint32_t maxDepthReached = 0u;

    void BuildNode(uint32_t nodeIdx, uint32_t begin, uint32_t end, uint32_t depth) {
        maxDepthReached = std::max(maxDepthReached, depth);

        TriAABB nodeBounds;
        TriAABB centroidBounds;
        for (uint32_t i = begin; i < end; ++i) {
            const TriBuildData& td = triData[triIndices[i]];
            nodeBounds.Expand(td.bounds);
            centroidBounds.Expand(td.centroid);
        }

        nodes[nodeIdx].minLeft = glm::vec4(nodeBounds.min, 0.0f);
        nodes[nodeIdx].maxCount = glm::vec4(nodeBounds.max, 0.0f);

        const uint32_t primCount = end - begin;
        if (primCount <= 1u || depth >= maxDepth) {
            nodes[nodeIdx].minLeft.w = std::bit_cast<float>(begin);
            nodes[nodeIdx].maxCount.w = std::bit_cast<float>(primCount);
            return;
        }

        const bool forceBalancedSplit = (maxDepth > 12u) && (depth >= maxDepth - 12u);

        int bestAxis = -1;
        uint32_t bestSplitBin = 0u;
        float bestCost = std::numeric_limits<float>::max();

        const float parentHalfArea = nodeBounds.HalfArea();
        if (!forceBalancedSplit && parentHalfArea > 1e-12f) {
            constexpr uint32_t kMaxBins = 32u;
            const uint32_t B = std::clamp(sahBins, 4u, kMaxBins);

            for (int axis = 0; axis < 3; ++axis) {
                const float cMin = centroidBounds.min[axis];
                const float cMax = centroidBounds.max[axis];
                const float cExtent = cMax - cMin;
                if (cExtent <= 1e-6f) {
                    continue;
                }

                std::array<uint32_t, kMaxBins> binCounts{};
                std::array<TriAABB, kMaxBins> binBounds{};

                const float scale = static_cast<float>(B) / cExtent;
                for (uint32_t i = begin; i < end; ++i) {
                    const TriBuildData& td = triData[triIndices[i]];
                    const float offset = (td.centroid[axis] - cMin) * scale;
                    const uint32_t binIdx = static_cast<uint32_t>(
                        std::clamp(static_cast<int>(offset), 0, static_cast<int>(B) - 1));
                    ++binCounts[binIdx];
                    binBounds[binIdx].Expand(td.bounds);
                }

                std::array<uint32_t, kMaxBins> leftCount{};
                std::array<float, kMaxBins> leftArea{};
                {
                    TriAABB runningBox;
                    uint32_t runningCount = 0u;
                    for (uint32_t b = 0; b + 1 < B; ++b) {
                        runningCount += binCounts[b];
                        runningBox.Expand(binBounds[b]);
                        leftCount[b] = runningCount;
                        leftArea[b] = runningBox.HalfArea();
                    }
                }

                std::array<uint32_t, kMaxBins> rightCount{};
                std::array<float, kMaxBins> rightArea{};
                {
                    TriAABB runningBox;
                    uint32_t runningCount = 0u;
                    for (uint32_t b = B - 1; b >= 1; --b) {
                        runningCount += binCounts[b];
                        runningBox.Expand(binBounds[b]);
                        rightCount[b - 1] = runningCount;
                        rightArea[b - 1] = runningBox.HalfArea();
                    }
                }

                for (uint32_t s = 0; s + 1 < B; ++s) {
                    if (leftCount[s] == 0u || rightCount[s] == 0u) {
                        continue;
                    }
                    const float sahCost = 0.125f +
                        (static_cast<float>(leftCount[s]) * leftArea[s] +
                         static_cast<float>(rightCount[s]) * rightArea[s]) / parentHalfArea;
                    if (sahCost < bestCost) {
                        bestCost = sahCost;
                        bestAxis = axis;
                        bestSplitBin = s;
                    }
                }
            }
        }

        const float leafCost = static_cast<float>(primCount);
        if (!forceBalancedSplit && primCount <= maxLeafSize && (bestAxis < 0 || bestCost >= leafCost)) {
            nodes[nodeIdx].minLeft.w = std::bit_cast<float>(begin);
            nodes[nodeIdx].maxCount.w = std::bit_cast<float>(primCount);
            return;
        }

        uint32_t mid = begin;
        if (bestAxis >= 0) {
            const float cMin = centroidBounds.min[bestAxis];
            const float cExtent = centroidBounds.max[bestAxis] - cMin;
            const float scale = static_cast<float>(std::clamp(sahBins, 4u, 32u)) / cExtent;

            auto splitIt = std::partition(
                triIndices.begin() + static_cast<std::ptrdiff_t>(begin),
                triIndices.begin() + static_cast<std::ptrdiff_t>(end),
                [&](uint32_t idx) {
                    const float offset = (triData[idx].centroid[bestAxis] - cMin) * scale;
                    const uint32_t b = static_cast<uint32_t>(
                        std::clamp(static_cast<int>(offset), 0, static_cast<int>(std::clamp(sahBins, 4u, 32u)) - 1));
                    return b <= bestSplitBin;
                });
            mid = static_cast<uint32_t>(splitIt - triIndices.begin());
        }

        if (bestAxis < 0 || mid == begin || mid == end) {
            if (!forceBalancedSplit && primCount <= maxLeafSize) {
                nodes[nodeIdx].minLeft.w = std::bit_cast<float>(begin);
                nodes[nodeIdx].maxCount.w = std::bit_cast<float>(primCount);
                return;
            }

            const glm::vec3 cExtentVec = centroidBounds.max - centroidBounds.min;
            int splitAxis = 0;
            if (cExtentVec.y > cExtentVec.x && cExtentVec.y >= cExtentVec.z) {
                splitAxis = 1;
            } else if (cExtentVec.z > cExtentVec.x && cExtentVec.z >= cExtentVec.y) {
                splitAxis = 2;
            }

            mid = begin + primCount / 2u;
            std::nth_element(
                triIndices.begin() + static_cast<std::ptrdiff_t>(begin),
                triIndices.begin() + static_cast<std::ptrdiff_t>(mid),
                triIndices.begin() + static_cast<std::ptrdiff_t>(end),
                [&](uint32_t a, uint32_t b) {
                    return triData[a].centroid[splitAxis] < triData[b].centroid[splitAxis];
                });
        }

        const uint32_t leftIdx = static_cast<uint32_t>(nodes.size());
        nodes.emplace_back();
        nodes.emplace_back();

        nodes[nodeIdx].minLeft.w = std::bit_cast<float>(leftIdx);
        nodes[nodeIdx].maxCount.w = std::bit_cast<float>(0u);

        BuildNode(leftIdx, begin, mid, depth + 1u);
        BuildNode(leftIdx + 1u, mid, end, depth + 1u);
    }
};

} // namespace

BVHBuildResult BVHBuilder::Build(Scene& scene, const BVHBuildSettings& settings) {
    BVHBuildResult result;

    scene.UpdateTransforms();

    const float pad = std::max(settings.aabbPadding, 1e-5f);
    std::vector<TriangleGPU> rawTriangles;
    std::vector<TriBuildData> triBuildData;

    for (size_t entIdx = 0; entIdx < scene.entities.size(); ++entIdx) {
        const Entity& ent = scene.entities[entIdx];
        if (!ent.visible) {
            continue;
        }

        if (ent.meshIndex == Entity::kInvalidIndex) {
            continue;
        }

        if (ent.meshIndex < 0 || static_cast<size_t>(ent.meshIndex) >= scene.meshes.size()) {
            ++result.skippedEntities;
            Logger::Warn("BVHBuilder", "Skipping entity '" + ent.name + "' with invalid meshIndex.");
            continue;
        }

        const Mesh& mesh = scene.meshes[static_cast<size_t>(ent.meshIndex)];
        const int32_t matIdx = (ent.materialIndex == Entity::kInvalidIndex)
            ? mesh.defaultMaterialIndex
            : ent.materialIndex;

        if (matIdx < 0 || static_cast<size_t>(matIdx) >= scene.materials.size()) {
            ++result.skippedEntities;
            Logger::Warn("BVHBuilder", "Skipping entity '" + ent.name + "' with invalid materialIndex.");
            continue;
        }

        if (mesh.vertices.empty() || mesh.indices.size() < 3u) {
            continue;
        }

        const glm::mat4& worldMat = ent.transform.GetWorldMatrix();
        const glm::mat3& normalMat = ent.transform.GetNormalMatrix();
        const float det = glm::determinant(glm::mat3(worldMat));
        if (!std::isfinite(det) || std::abs(det) <= 1e-12f) {
            ++result.skippedEntities;
            Logger::Warn("BVHBuilder", "Skipping entity '" + ent.name + "' with singular transform.");
            continue;
        }

        const bool flipWinding = (det < 0.0f);
        const Material& mat = scene.materials[static_cast<size_t>(matIdx)];

        for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3u) {
            const uint32_t i0 = mesh.indices[i + 0u];
            const uint32_t i1 = mesh.indices[i + 1u];
            const uint32_t i2 = mesh.indices[i + 2u];
            if (i0 >= mesh.vertices.size() || i1 >= mesh.vertices.size() || i2 >= mesh.vertices.size()) {
                ++result.skippedDegenerateTriangles;
                continue;
            }

            const Vertex& v0 = mesh.vertices[i0];
            const Vertex& v1 = mesh.vertices[i1];
            const Vertex& v2 = mesh.vertices[i2];

            glm::vec3 p0 = glm::vec3(worldMat * glm::vec4(v0.position, 1.0f));
            glm::vec3 p1 = glm::vec3(worldMat * glm::vec4(v1.position, 1.0f));
            glm::vec3 p2 = glm::vec3(worldMat * glm::vec4(v2.position, 1.0f));
            if (!IsFiniteVec3(p0) || !IsFiniteVec3(p1) || !IsFiniteVec3(p2)) {
                ++result.skippedDegenerateTriangles;
                continue;
            }

            glm::vec3 n0 = normalMat * v0.normal;
            glm::vec3 n1 = normalMat * v1.normal;
            glm::vec3 n2 = normalMat * v2.normal;

            glm::vec2 uv0 = IsFiniteVec2(v0.texUV) ? v0.texUV : glm::vec2(0.0f);
            glm::vec2 uv1 = IsFiniteVec2(v1.texUV) ? v1.texUV : glm::vec2(0.0f);
            glm::vec2 uv2 = IsFiniteVec2(v2.texUV) ? v2.texUV : glm::vec2(0.0f);

            if (flipWinding) {
                std::swap(p1, p2);
                std::swap(n1, n2);
                std::swap(uv1, uv2);
            }

            const glm::vec3 crossVec = glm::cross(p1 - p0, p2 - p0);
            const float crossLenSq = glm::dot(crossVec, crossVec);
            if (!std::isfinite(crossLenSq) || crossLenSq <= 1e-20f) {
                ++result.skippedDegenerateTriangles;
                continue;
            }

            const glm::vec3 geomNormal = crossVec / std::sqrt(crossLenSq);
            n0 = SafeNormalizeNormal(n0, geomNormal);
            n1 = SafeNormalizeNormal(n1, geomNormal);
            n2 = SafeNormalizeNormal(n2, geomNormal);

            TriangleGPU gpuTri{};
            gpuTri.v0_u0 = glm::vec4(p0, uv0.x);
            gpuTri.v1_v0 = glm::vec4(p1, uv0.y);
            gpuTri.v2_u1 = glm::vec4(p2, uv1.x);
            gpuTri.n0_v1 = glm::vec4(n0, uv1.y);
            gpuTri.n1_u2 = glm::vec4(n1, uv2.x);
            gpuTri.n2_v2 = glm::vec4(n2, uv2.y);
            gpuTri.meta = glm::uvec4(
                static_cast<uint32_t>(matIdx),
                ent.id,
                kInvalidGPUIndex,
                mat.flags);
            rawTriangles.push_back(gpuTri);

            TriBuildData td{};
            td.bounds.Expand(p0);
            td.bounds.Expand(p1);
            td.bounds.Expand(p2);
            for (int axis = 0; axis < 3; ++axis) {
                if ((td.bounds.max[axis] - td.bounds.min[axis]) < pad) {
                    const float center = 0.5f * (td.bounds.min[axis] + td.bounds.max[axis]);
                    td.bounds.min[axis] = center - 0.5f * pad;
                    td.bounds.max[axis] = center + 0.5f * pad;
                }
            }
            td.centroid = (p0 + p1 + p2) * (1.0f / 3.0f);
            triBuildData.push_back(td);
        }
    }

    const uint32_t triCount = static_cast<uint32_t>(rawTriangles.size());
    if (triCount == 0u) {
        return result;
    }

    std::vector<uint32_t> triIndices(triCount);
    std::iota(triIndices.begin(), triIndices.end(), 0u);

    result.nodes.reserve(static_cast<size_t>(2u * triCount - 1u));
    result.nodes.emplace_back();

    BVHBuildContext ctx{
        triBuildData,
        triIndices,
        result.nodes,
        std::clamp(settings.sahBins, 4u, 32u),
        std::clamp(settings.maxLeafSize, 1u, 16u),
        std::clamp(settings.maxDepth, 1u, 64u),
        0u
    };
    ctx.BuildNode(0u, 0u, triCount, 1u);

    result.triangles.resize(triCount);
    for (uint32_t i = 0; i < triCount; ++i) {
        result.triangles[i] = rawTriangles[triIndices[i]];
    }

    for (uint32_t triIdx = 0; triIdx < triCount; ++triIdx) {
        TriangleGPU& tri = result.triangles[triIdx];
        const Material& mat = scene.materials[tri.meta.x];
        if (!mat.IsEmissive()) {
            tri.meta.z = kInvalidGPUIndex;
            continue;
        }

        const glm::vec3 v0 = glm::vec3(tri.v0_u0);
        const glm::vec3 v1 = glm::vec3(tri.v1_v0);
        const glm::vec3 v2 = glm::vec3(tri.v2_u1);
        const glm::vec3 edge1 = v1 - v0;
        const glm::vec3 edge2 = v2 - v0;
        const float area = 0.5f * glm::length(glm::cross(edge1, edge2));
        if (!std::isfinite(area) || area <= 1e-12f) {
            tri.meta.z = kInvalidGPUIndex;
            continue;
        }

        const uint32_t lightID = static_cast<uint32_t>(result.lights.size());
        tri.meta.z = lightID;

        LightGPU light{};
        light.v0_area = glm::vec4(v0, area);
        light.edge1_type = glm::vec4(edge1, std::bit_cast<float>(0u));
        light.edge2_pad = glm::vec4(edge2, std::bit_cast<float>(triIdx));
        light.emission_pdf = glm::vec4(mat.emissionColor * mat.emissionStrength, 0.0f);
        result.lights.push_back(light);
    }

    if (!result.lights.empty()) {
        const float selectionPdf = 1.0f / static_cast<float>(result.lights.size());
        for (LightGPU& light : result.lights) {
            light.emission_pdf.w = selectionPdf;
        }
    }

    result.totalTriangles = triCount;
    result.nodeCount = static_cast<uint32_t>(result.nodes.size());
    result.bvhDepth = ctx.maxDepthReached;
    return result;
}

} // namespace RealityTransformer
