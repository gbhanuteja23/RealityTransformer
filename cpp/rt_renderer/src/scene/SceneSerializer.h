#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace RealityTransformer {

class Scene;

struct SerializeResult {
    bool success = false;
    std::string error;
};

class SceneSerializer {
public:
    static SerializeResult SaveToFile(const Scene& scene, const std::filesystem::path& path);
    static SerializeResult LoadFromFile(Scene& scene, const std::filesystem::path& path);

    static std::string SerializeToString(const Scene& scene, const std::filesystem::path& baseDir = {});
    static SerializeResult DeserializeFromString(
        Scene& scene,
        std::string_view jsonText,
        const std::filesystem::path& baseDir = {});
};

} // namespace RealityTransformer
