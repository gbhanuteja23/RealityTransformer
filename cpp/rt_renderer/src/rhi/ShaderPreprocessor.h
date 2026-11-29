#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace RealityTransformer {

struct ShaderPreprocessOptions {
    std::vector<std::filesystem::path> includeDirs;
    std::vector<std::pair<std::string, std::string>> defines;
};

struct ShaderPreprocessResult {
    bool success = false;
    std::string source;
    std::vector<std::string> sourceFiles; // index == GLSL sourceId (0 = root)
    std::string errorMessage;
};

// Lightweight GLSL preprocessor supporting recursive #include, #pragma once,
// #line mapping, and literal #if 0 / #if 1 / #elif / #else / #endif dead-branch skipping.
// Note: #include "..." resolves relative to the including file's directory
// ('.' for bare relative filenames passed to PreprocessFile; baseDir for PreprocessSource,
// skipped when baseDir is empty) and then options.includeDirs.
// Conditional #ifdef, #ifndef, and #if defined(...) branches expand conservatively.
class ShaderPreprocessor {
public:
    static ShaderPreprocessResult PreprocessFile(
        const std::filesystem::path& filePath,
        const ShaderPreprocessOptions& options = {});

    static ShaderPreprocessResult PreprocessSource(
        std::string_view source,
        const std::string& virtualName,
        const std::filesystem::path& baseDir,
        const ShaderPreprocessOptions& options = {});

    // Translates Mesa ("7:43(2): error:..."), NVIDIA ("7(43) : ..."), and Intel ("ERROR: 7:43: ...")
    // back to "<sourceFiles[7]>:43..."
    static std::string FormatInfoLog(
        std::string_view rawLog,
        const std::vector<std::string>& sourceFiles);
};

} // namespace RealityTransformer
