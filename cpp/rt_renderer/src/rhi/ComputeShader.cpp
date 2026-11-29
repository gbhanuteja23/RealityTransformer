#include "rhi/ComputeShader.h"

#include "core/Logger.h"

#include <glm/gtc/type_ptr.hpp>

#include <sstream>
#include <utility>

namespace RealityTransformer {

namespace {

std::string QueryShaderInfoLog(GLuint shader) {
    GLint logLen = 0;
    glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &logLen);
    if (logLen <= 1) {
        return {};
    }
    std::string log(static_cast<size_t>(logLen), '\0');
    GLsizei written = 0;
    glGetShaderInfoLog(shader, logLen, &written, log.data());
    if (written > 0) {
        log.resize(static_cast<size_t>(written));
    }
    while (!log.empty() && (log.back() == '\0' || log.back() == '\n' || log.back() == '\r')) {
        log.pop_back();
    }
    return log;
}

std::string QueryProgramInfoLog(GLuint program) {
    GLint logLen = 0;
    glGetProgramiv(program, GL_INFO_LOG_LENGTH, &logLen);
    if (logLen <= 1) {
        return {};
    }
    std::string log(static_cast<size_t>(logLen), '\0');
    GLsizei written = 0;
    glGetProgramInfoLog(program, logLen, &written, log.data());
    if (written > 0) {
        log.resize(static_cast<size_t>(written));
    }
    while (!log.empty() && (log.back() == '\0' || log.back() == '\n' || log.back() == '\r')) {
        log.pop_back();
    }
    return log;
}

} // namespace

ComputeShader::~ComputeShader() {
    Release();
}

ComputeShader::ComputeShader(ComputeShader&& other) noexcept
    : m_ProgramID(std::exchange(other.m_ProgramID, 0))
    , m_UniformLocations(std::move(other.m_UniformLocations))
{
}

ComputeShader& ComputeShader::operator=(ComputeShader&& other) noexcept {
    if (this != &other) {
        Release();
        m_ProgramID = std::exchange(other.m_ProgramID, 0);
        m_UniformLocations = std::move(other.m_UniformLocations);
    }
    return *this;
}

void ComputeShader::Release() {
    if (m_ProgramID != 0) {
        glDeleteProgram(m_ProgramID);
        m_ProgramID = 0;
    }
    m_UniformLocations.clear();
}

std::optional<ComputeShader> ComputeShader::CreateFromFile(
    const std::filesystem::path& compPath,
    const ShaderPreprocessOptions& options,
    std::string* outErrorLog)
{
    const auto compRes = ShaderPreprocessor::PreprocessFile(compPath, options);
    if (!compRes.success) {
        if (outErrorLog) {
            *outErrorLog = compRes.errorMessage;
        }
        Logger::Error("ComputeShader", compRes.errorMessage);
        return std::nullopt;
    }
    return CreateFromPreprocessed(compRes, outErrorLog);
}

std::optional<ComputeShader> ComputeShader::CreateFromSource(
    std::string_view compSource,
    const std::string& compName,
    const ShaderPreprocessOptions& options,
    std::string* outErrorLog)
{
    const auto compRes = ShaderPreprocessor::PreprocessSource(compSource, compName, {}, options);
    if (!compRes.success) {
        if (outErrorLog) {
            *outErrorLog = compRes.errorMessage;
        }
        Logger::Error("ComputeShader", compRes.errorMessage);
        return std::nullopt;
    }
    return CreateFromPreprocessed(compRes, outErrorLog);
}

std::optional<ComputeShader> ComputeShader::CreateFromPreprocessed(
    const ShaderPreprocessResult& compResult,
    std::string* outErrorLog)
{
    const GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    if (shader == 0) {
        const std::string err = "COMPUTE shader creation failed";
        if (outErrorLog) {
            *outErrorLog = err;
        }
        Logger::Error("ComputeShader", err);
        return std::nullopt;
    }

    const char* srcPtr = compResult.source.c_str();
    const GLint srcLen = static_cast<GLint>(compResult.source.size());
    glShaderSource(shader, 1, &srcPtr, &srcLen);
    glCompileShader(shader);

    GLint compiled = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (compiled == GL_FALSE) {
        const std::string rawLog = QueryShaderInfoLog(shader);
        const std::string formattedLog = ShaderPreprocessor::FormatInfoLog(rawLog, compResult.sourceFiles);
        std::ostringstream oss;
        oss << "COMPUTE shader compilation failed";
        if (!compResult.sourceFiles.empty()) {
            oss << " (" << compResult.sourceFiles[0] << ')';
        }
        oss << ":\n" << formattedLog;
        const std::string err = oss.str();
        glDeleteShader(shader);
        if (outErrorLog) {
            *outErrorLog = err;
        }
        Logger::Error("ComputeShader", err);
        return std::nullopt;
    }

    const GLuint program = glCreateProgram();
    if (program == 0) {
        glDeleteShader(shader);
        const std::string err = "glCreateProgram() failed";
        if (outErrorLog) {
            *outErrorLog = err;
        }
        Logger::Error("ComputeShader", err);
        return std::nullopt;
    }

    glAttachShader(program, shader);
    glLinkProgram(program);
    glDetachShader(program, shader);
    glDeleteShader(shader);

    GLint linked = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (linked == GL_FALSE) {
        const std::string rawLog = QueryProgramInfoLog(program);
        const std::string formattedLog = ShaderPreprocessor::FormatInfoLog(rawLog, compResult.sourceFiles);
        std::ostringstream oss;
        oss << "Compute shader program link failed";
        if (!compResult.sourceFiles.empty()) {
            oss << " (" << compResult.sourceFiles[0] << ')';
        }
        oss << ":\n" << formattedLog;
        const std::string err = oss.str();
        glDeleteProgram(program);
        if (outErrorLog) {
            *outErrorLog = err;
        }
        Logger::Error("ComputeShader", err);
        return std::nullopt;
    }

    ComputeShader cs;
    cs.m_ProgramID = program;
    return cs;
}

void ComputeShader::Bind() const {
    glUseProgram(m_ProgramID);
}

void ComputeShader::Unbind() {
    glUseProgram(0);
}

void ComputeShader::Dispatch(
    uint32_t groupsX,
    uint32_t groupsY,
    uint32_t groupsZ,
    GLbitfield barrierMask) const
{
    if (m_ProgramID == 0) {
        return;
    }
    glUseProgram(m_ProgramID);
    glDispatchCompute(groupsX, groupsY, groupsZ);
    if (barrierMask != 0) {
        glMemoryBarrier(barrierMask);
    }
}

void ComputeShader::MemoryBarrier(GLbitfield barrierMask) {
    glMemoryBarrier(barrierMask);
}

GLint ComputeShader::GetUniformLocation(std::string_view name) const {
    if (m_ProgramID == 0) {
        return -1;
    }
    const std::string key(name);
    const auto it = m_UniformLocations.find(key);
    if (it != m_UniformLocations.end()) {
        return it->second;
    }
    const GLint loc = glGetUniformLocation(m_ProgramID, key.c_str());
    m_UniformLocations.emplace(key, loc);
    return loc;
}

void ComputeShader::SetInt(std::string_view name, int value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniform1i(m_ProgramID, loc, value);
    }
}

void ComputeShader::SetUint(std::string_view name, uint32_t value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniform1ui(m_ProgramID, loc, value);
    }
}

void ComputeShader::SetFloat(std::string_view name, float value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniform1f(m_ProgramID, loc, value);
    }
}

void ComputeShader::SetVec2(std::string_view name, const glm::vec2& value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniform2fv(m_ProgramID, loc, 1, glm::value_ptr(value));
    }
}

void ComputeShader::SetVec3(std::string_view name, const glm::vec3& value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniform3fv(m_ProgramID, loc, 1, glm::value_ptr(value));
    }
}

void ComputeShader::SetVec4(std::string_view name, const glm::vec4& value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniform4fv(m_ProgramID, loc, 1, glm::value_ptr(value));
    }
}

void ComputeShader::SetMat3(std::string_view name, const glm::mat3& value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniformMatrix3fv(m_ProgramID, loc, 1, GL_FALSE, glm::value_ptr(value));
    }
}

void ComputeShader::SetMat4(std::string_view name, const glm::mat4& value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniformMatrix4fv(m_ProgramID, loc, 1, GL_FALSE, glm::value_ptr(value));
    }
}

} // namespace RealityTransformer
