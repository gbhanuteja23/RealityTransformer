#pragma once

#include <filesystem>

namespace RealityTransformer {

class Scene;

namespace BuiltinScenes {

std::filesystem::path ResolveDefaultAssetsRoot();

bool LoadCornellBox(Scene& scene);

bool LoadPBRShowcase(
    Scene& scene,
    const std::filesystem::path& assetsRoot = ResolveDefaultAssetsRoot());

} // namespace BuiltinScenes
} // namespace RealityTransformer
