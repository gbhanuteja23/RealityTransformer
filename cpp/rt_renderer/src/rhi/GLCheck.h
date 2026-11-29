#pragma once

#include <glad/gl.h>

#include <string_view>

namespace RealityTransformer {

struct GLStateExpectation {
    GLuint expectedFBO = 0;
    GLuint expectedProgram = 0;
    bool checkFBO = true;
    bool checkProgram = false;
};

class GLCheck {
public:
    static const char* ErrorToString(GLenum error) noexcept;
    static void ClearErrors();
    static bool VerifyCleanGLState(const char* contextLabel, const GLStateExpectation& expected = {});
};

class ScopedGLDebugGroup {
public:
    explicit ScopedGLDebugGroup(std::string_view name);
    ~ScopedGLDebugGroup();

    ScopedGLDebugGroup(const ScopedGLDebugGroup&) = delete;
    ScopedGLDebugGroup& operator=(const ScopedGLDebugGroup&) = delete;

private:
    bool m_Pushed = false;
};

} // namespace RealityTransformer
