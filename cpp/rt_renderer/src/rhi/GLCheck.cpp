#include "rhi/GLCheck.h"

#include "core/Logger.h"

#include <sstream>

namespace RealityTransformer {

const char* GLCheck::ErrorToString(GLenum error) noexcept {
    switch (error) {
        case GL_NO_ERROR:                      return "GL_NO_ERROR";
        case GL_INVALID_ENUM:                  return "GL_INVALID_ENUM";
        case GL_INVALID_VALUE:                 return "GL_INVALID_VALUE";
        case GL_INVALID_OPERATION:             return "GL_INVALID_OPERATION";
        case GL_STACK_OVERFLOW:                return "GL_STACK_OVERFLOW";
        case GL_STACK_UNDERFLOW:               return "GL_STACK_UNDERFLOW";
        case GL_OUT_OF_MEMORY:                 return "GL_OUT_OF_MEMORY";
        case GL_INVALID_FRAMEBUFFER_OPERATION: return "GL_INVALID_FRAMEBUFFER_OPERATION";
        default:                               return "GL_UNKNOWN_ERROR";
    }
}

void GLCheck::ClearErrors() {
    for (int i = 0; i < 64; ++i) {
        if (glGetError() == GL_NO_ERROR) {
            break;
        }
    }
}

bool GLCheck::VerifyCleanGLState(const char* contextLabel, const GLStateExpectation& expected) {
    bool clean = true;
    const char* label = contextLabel ? contextLabel : "<unnamed>";

    for (int i = 0; i < 64; ++i) {
        const GLenum err = glGetError();
        if (err == GL_NO_ERROR) {
            break;
        }
        clean = false;
        std::ostringstream oss;
        oss << "[" << label << "] OpenGL error: " << ErrorToString(err)
            << " (0x" << std::hex << err << std::dec << ")";
        Logger::Error("GLCheck", oss.str());
    }

    if (expected.checkFBO) {
        GLint drawFBO = 0;
        GLint readFBO = 0;
        glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &drawFBO);
        glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &readFBO);
        if (static_cast<GLuint>(drawFBO) != expected.expectedFBO ||
            static_cast<GLuint>(readFBO) != expected.expectedFBO) {
            clean = false;
            std::ostringstream oss;
            oss << "[" << label << "] Framebuffer state leak: drawFBO=" << drawFBO
                << ", readFBO=" << readFBO << ", expected=" << expected.expectedFBO;
            Logger::Error("GLCheck", oss.str());
        }
    }

    if (expected.checkProgram) {
        GLint currentProgram = 0;
        glGetIntegerv(GL_CURRENT_PROGRAM, &currentProgram);
        if (static_cast<GLuint>(currentProgram) != expected.expectedProgram) {
            clean = false;
            std::ostringstream oss;
            oss << "[" << label << "] Program state leak: currentProgram=" << currentProgram
                << ", expected=" << expected.expectedProgram;
            Logger::Error("GLCheck", oss.str());
        }
    }

    return clean;
}

ScopedGLDebugGroup::ScopedGLDebugGroup(std::string_view name) {
    if ((GLAD_GL_KHR_debug || GLAD_GL_VERSION_4_3) && glPushDebugGroup != nullptr) {
        glPushDebugGroup(
            GL_DEBUG_SOURCE_APPLICATION,
            0,
            static_cast<GLsizei>(name.size()),
            name.data());
        m_Pushed = true;
    }
}

ScopedGLDebugGroup::~ScopedGLDebugGroup() {
    if (m_Pushed && glPopDebugGroup != nullptr) {
        glPopDebugGroup();
    }
}

} // namespace RealityTransformer
