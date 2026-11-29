#pragma once

#include "rhi/Texture2D.h"

#include <glm/vec3.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace RealityTransformer {

class Scene;

struct ModelLoadOptions {
    bool flipGltfUVsToBottomLeft = true;
    bool generateSmoothNormalsIfMissing = true;
    bool loadGPUTextures = false;
    glm::vec3 rootTranslation{ 0.0f, 0.0f, 0.0f };
    glm::vec3 rootRotationEulerDeg{ 0.0f, 0.0f, 0.0f };
    float uniformScale = 1.0f;
};

struct ModelLoadResult {
    bool success = false;
    std::string error;
    std::vector<uint32_t> createdEntities;
    std::vector<uint32_t> createdMeshes;
    std::vector<uint32_t> createdMaterials;
};

class ModelLoader {
public:
    static ModelLoadResult LoadObj(
        Scene& scene,
        const std::filesystem::path& objPath,
        const ModelLoadOptions& options = {});

    static ModelLoadResult LoadGltf(
        Scene& scene,
        const std::filesystem::path& gltfPath,
        const ModelLoadOptions& options = {});

    static ModelLoadResult LoadModel(
        Scene& scene,
        const std::filesystem::path& path,
        const ModelLoadOptions& options = {});

    static std::optional<Texture2D> LoadTextureSafe(
        const std::filesystem::path& path,
        bool srgb,
        bool flipVertically = true,
        TextureFilter filter = TextureFilter::LinearMipmapLinear);

    static std::filesystem::path ResolvePortablePath(
        const std::filesystem::path& baseDir,
        std::string_view rawUriOrPath);
};

} // namespace RealityTransformer
