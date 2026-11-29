#pragma once

#include "scene/Transform.h"

#include <cstdint>
#include <string>
#include <vector>

namespace RealityTransformer {

struct Entity {
    static constexpr int32_t kInvalidIndex = -1;

    uint32_t id = 0;
    std::string name = "Entity";
    Transform transform{};
    int32_t meshIndex = kInvalidIndex;
    int32_t materialIndex = kInvalidIndex;
    bool visible = true;
    int32_t parentIndex = kInvalidIndex;
    std::vector<uint32_t> children;
};

} // namespace RealityTransformer
