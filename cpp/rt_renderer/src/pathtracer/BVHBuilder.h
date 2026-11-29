#pragma once

#include "pathtracer/GPUStructs.h"
#include "scene/Scene.h"

#include <cstdint>
#include <vector>

namespace RealityTransformer {

struct BVHBuildSettings {
    uint32_t sahBins = 16u;
    uint32_t maxLeafSize = 4u;
    uint32_t maxDepth = 64u;
    float aabbPadding = 1e-4f;
};

struct BVHBuildResult {
    std::vector<BVHNodeGPU> nodes;
    std::vector<TriangleGPU> triangles;
    std::vector<LightGPU> lights;
    uint32_t totalTriangles = 0;
    uint32_t nodeCount = 0;
    uint32_t bvhDepth = 0;
    uint32_t skippedEntities = 0;
    uint32_t skippedDegenerateTriangles = 0;
};

class BVHBuilder {
public:
    static BVHBuildResult Build(Scene& scene, const BVHBuildSettings& settings = {});
};

} // namespace RealityTransformer
