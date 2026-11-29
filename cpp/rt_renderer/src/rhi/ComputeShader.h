#pragma once

#include "rhi/ShaderPreprocessor.h"

#include <glad/gl.h>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace RealityTransformer {

class ComputeShader {
public:
    ComputeShader() = default;
    ~ComputeShader();

    ComputeShader(const ComputeShader&) = delete;
    ComputeShader& operator=(const ComputeShader&) = delete;
    ComputeShader(ComputeShader&& other) noexcept;
    ComputeShader& operator=(ComputeShader&& other) noexcept;

    static std::optional<ComputeShader> CreateFromFile(
        const std::filesystem::path& compPath,
        const ShaderPreprocessOptions& options = {},
        std::string* outErrorLog = nullptr);

    static std::optional<ComputeShader> CreateFromSource(
        std::string_view compSource,
        const std::string& compName = "compute.comp",
        const ShaderPreprocessOptions& options = {},
        std::string* outErrorLog = nullptr);

    void Bind() const;
    static void Unbind();

    void Dispatch(
        uint32_t groupsX,
        uint32_t groupsY = 1,
        uint32_t groupsZ = 1,
        GLbitfield barrierMask = GL_SHADER_STORAGE_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT) const;

    static void MemoryBarrier(GLbitfield barrierMask);

    GLint GetUniformLocation(std::string_view name) const;
    void SetInt(std::string_view name, int value) const;
    void SetUint(std::string_view name, uint32_t value) const;
    void SetFloat(std::string_view name, float value) const;
    void SetVec2(std::string_view name, const glm::vec2& value) const;
    void SetVec3(std::string_view name, const glm::vec3& value) const;
    void SetVec4(std::string_view name, const glm::vec4& value) const;
    void SetMat3(std::string_view name, const glm::mat3& value) const;
    void SetMat4(std::string_view name, const glm::mat4& value) const;

    GLuint GetID() const noexcept { return m_ProgramID; }
    bool IsValid() const noexcept { return m_ProgramID != 0; }
    explicit operator bool() const noexcept { return IsValid(); }

private:
    static std::optional<ComputeShader> CreateFromPreprocessed(
        const ShaderPreprocessResult& compResult,
        std::string* outErrorLog);

    void Release();

    GLuint m_ProgramID = 0;
    mutable std::unordered_map<std::string, GLint> m_UniformLocations;
};

} // namespace RealityTransformer
