#pragma once

#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if __has_include(<glad/gl.h>)
#include <glad/gl.h>
#define RT_E2E_HAS_GLAD 1
#elif __has_include(<glad/glad.h>)
#include <glad/glad.h>
#define RT_E2E_HAS_GLAD 1
#else
#define RT_E2E_HAS_GLAD 0
#endif

#if __has_include(<GLFW/glfw3.h>)
#include <GLFW/glfw3.h>
#define RT_E2E_HAS_GLFW 1
#else
#define RT_E2E_HAS_GLFW 0
#endif

namespace RealityTransformer::E2E {

struct ShaderMemberLayout {
    std::string name;
    int32_t offset = -1;
    int32_t arrayStride = -1;
    int32_t topLevelArrayStride = -1;
};

struct ShaderBlockLayout {
    bool valid = false;
    std::string blockName;
    int32_t bufferDataSize = -1;
    std::vector<ShaderMemberLayout> members;
    std::string error;
};

#if RT_E2E_HAS_GLAD && RT_E2E_HAS_GLFW

class ScopedGL46Context {
public:
    ScopedGL46Context(int width = 320, int height = 240, const char* title = "RealityE2E") {
        if (!glfwInit()) {
            m_Error = "glfwInit failed";
            return;
        }
        m_GlfwInitialized = true;
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, GLFW_TRUE);

        m_Window = glfwCreateWindow(width, height, title, nullptr, nullptr);
        if (!m_Window) {
            m_Error = "glfwCreateWindow(4.6 Core) failed";
            glfwTerminate();
            m_GlfwInitialized = false;
            return;
        }
        glfwMakeContextCurrent(m_Window);
#if defined(GLAD_GL) || defined(GLAD_GENERATOR_VERSION) || defined(GLAD_OPTION_GL_LOADER) || defined(GLAD_VERSION_MAJOR)
        // Glad2: gladLoadGL(GLADloadfunc)
        if (!gladLoadGL(reinterpret_cast<GLADloadfunc>(glfwGetProcAddress))) {
            m_Error = "Glad OpenGL 4.6 loader failed";
            glfwDestroyWindow(m_Window);
            m_Window = nullptr;
            glfwTerminate();
            m_GlfwInitialized = false;
            return;
        }
#else
        // Glad1: gladLoadGLLoader(GLADloadproc)
        if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
            m_Error = "Glad OpenGL loader failed";
            glfwDestroyWindow(m_Window);
            m_Window = nullptr;
            glfwTerminate();
            m_GlfwInitialized = false;
            return;
        }
#endif
        m_Valid = true;
    }

    ~ScopedGL46Context() {
        if (m_Window) {
            glfwDestroyWindow(m_Window);
            m_Window = nullptr;
        }
        if (m_GlfwInitialized) {
            glfwTerminate();
            m_GlfwInitialized = false;
        }
    }

    ScopedGL46Context(const ScopedGL46Context&) = delete;
    ScopedGL46Context& operator=(const ScopedGL46Context&) = delete;

    bool IsValid() const { return m_Valid; }
    const std::string& GetError() const { return m_Error; }
    GLFWwindow* GetWindow() const { return m_Window; }

private:
    GLFWwindow* m_Window = nullptr;
    bool m_GlfwInitialized = false;
    bool m_Valid = false;
    std::string m_Error;
};

inline bool AssertCleanGLState(const char* label) {
    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        std::cerr << "[E2E GL ERROR] (" << (label ? label : "unknown")
                  << ") glGetError=0x" << std::hex << err << std::dec << "\n";
        while (glGetError() != GL_NO_ERROR) {
        }
        return false;
    }
    return true;
}

inline ShaderBlockLayout IntrospectSSBOLayout(
    uint32_t program,
    const std::string& blockName,
    const std::vector<std::string>& memberNames) {
    ShaderBlockLayout layout;
    layout.blockName = blockName;
    if (program == 0 || !glIsProgram(program)) {
        layout.error = "Invalid GL program handle";
        return layout;
    }

    GLuint blockIdx = glGetProgramResourceIndex(program, GL_SHADER_STORAGE_BLOCK, blockName.c_str());
    if (blockIdx == GL_INVALID_INDEX) {
        layout.error = "SSBO block not found: " + blockName;
        return layout;
    }

    GLenum sizeProp = GL_BUFFER_DATA_SIZE;
    GLint dataSize = -1;
    glGetProgramResourceiv(program, GL_SHADER_STORAGE_BLOCK, blockIdx, 1, &sizeProp, 1, nullptr, &dataSize);
    layout.bufferDataSize = dataSize;

    for (const auto& mName : memberNames) {
        GLuint varIdx = glGetProgramResourceIndex(program, GL_BUFFER_VARIABLE, mName.c_str());
        if (varIdx == GL_INVALID_INDEX) {
            layout.error = "SSBO variable not found: " + mName;
            return layout;
        }
        const GLenum props[3] = {GL_OFFSET, GL_ARRAY_STRIDE, GL_TOP_LEVEL_ARRAY_STRIDE};
        GLint vals[3] = {-1, -1, -1};
        glGetProgramResourceiv(program, GL_BUFFER_VARIABLE, varIdx, 3, props, 3, nullptr, vals);
        layout.members.push_back(ShaderMemberLayout{mName, vals[0], vals[1], vals[2]});
    }

    layout.valid = AssertCleanGLState("IntrospectSSBOLayout");
    return layout;
}

inline ShaderBlockLayout IntrospectUBOLayout(
    uint32_t program,
    const std::string& blockName,
    const std::vector<std::string>& memberNames) {
    ShaderBlockLayout layout;
    layout.blockName = blockName;
    if (program == 0 || !glIsProgram(program)) {
        layout.error = "Invalid GL program handle";
        return layout;
    }

    GLuint blockIdx = glGetProgramResourceIndex(program, GL_UNIFORM_BLOCK, blockName.c_str());
    if (blockIdx == GL_INVALID_INDEX) {
        layout.error = "UBO block not found: " + blockName;
        return layout;
    }

    GLenum sizeProp = GL_BUFFER_DATA_SIZE;
    GLint dataSize = -1;
    glGetProgramResourceiv(program, GL_UNIFORM_BLOCK, blockIdx, 1, &sizeProp, 1, nullptr, &dataSize);
    layout.bufferDataSize = dataSize;

    for (const auto& mName : memberNames) {
        GLuint varIdx = glGetProgramResourceIndex(program, GL_UNIFORM, mName.c_str());
        if (varIdx == GL_INVALID_INDEX) {
            layout.error = "UBO uniform not found: " + mName;
            return layout;
        }
        const GLenum props[2] = {GL_OFFSET, GL_ARRAY_STRIDE};
        GLint vals[2] = {-1, -1};
        glGetProgramResourceiv(program, GL_UNIFORM, varIdx, 2, props, 2, nullptr, vals);
        layout.members.push_back(ShaderMemberLayout{mName, vals[0], vals[1], -1});
    }

    layout.valid = AssertCleanGLState("IntrospectUBOLayout");
    return layout;
}

inline std::vector<float> ReadTextureRGBA32F(uint32_t texId, int width, int height) {
    std::vector<float> pixels(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u, 0.0f);
    if (texId == 0 || width <= 0 || height <= 0) {
        return pixels;
    }
    glGetTextureImage(
        texId,
        0,
        GL_RGBA,
        GL_FLOAT,
        static_cast<GLsizei>(pixels.size() * sizeof(float)),
        pixels.data()
    );
    return pixels;
}

#endif  // RT_E2E_HAS_GLAD && RT_E2E_HAS_GLFW

inline bool WritePPM_RGBA8(const std::string& path, int width, int height, const std::vector<uint8_t>& rgba) {
    if (width <= 0 || height <= 0 || rgba.size() < static_cast<size_t>(width) * static_cast<size_t>(height) * 4u) {
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        return false;
    }
    out << "P6\n" << width << " " << height << "\n255\n";
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
            char rgb[3] = {
                static_cast<char>(rgba[idx]),
                static_cast<char>(rgba[idx + 1]),
                static_cast<char>(rgba[idx + 2]),
            };
            out.write(rgb, 3);
        }
    }
    return static_cast<bool>(out);
}

}  // namespace RealityTransformer::E2E
