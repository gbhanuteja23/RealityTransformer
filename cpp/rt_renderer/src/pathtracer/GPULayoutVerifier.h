#pragma once

#include <glad/gl.h>

#include <filesystem>

namespace RealityTransformer {

class GPULayoutVerifier {
public:
    static bool VerifyAll(const std::filesystem::path& shadersDir);
    static bool VerifyUBOs(const std::filesystem::path& shadersDir);
    static bool VerifySSBOProgram(GLuint program);
    static bool VerifyUBOProgram(GLuint program);
};

} // namespace RealityTransformer
