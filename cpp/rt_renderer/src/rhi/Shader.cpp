#include "rhi/Shader.h"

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

const char* StageName(GLenum type) noexcept {
    switch (type) {
        case GL_VERTEX_SHADER:   return "VERTEX";
        case GL_FRAGMENT_SHADER: return "FRAGMENT";
        case GL_COMPUTE_SHADER:  return "COMPUTE";
        default:                 return "SHADER";
    }
}

GLuint CompileStage(
    GLenum stageType,
    const ShaderPreprocessResult& preproc,
    std::string& outError)
{
    const GLuint shader = glCreateShader(stageType);
    if (shader == 0) {
        outError = std::string(StageName(stageType)) + " shader creation failed";
        return 0;
    }

    const char* srcPtr = preproc.source.c_str();
    const GLint srcLen = static_cast<GLint>(preproc.source.size());
    glShaderSource(shader, 1, &srcPtr, &srcLen);
    glCompileShader(shader);

    GLint compiled = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (compiled == GL_FALSE) {
        const std::string rawLog = QueryShaderInfoLog(shader);
        const std::string formattedLog = ShaderPreprocessor::FormatInfoLog(rawLog, preproc.sourceFiles);
        std::ostringstream oss;
        oss << StageName(stageType) << " shader compilation failed";
        if (!preproc.sourceFiles.empty()) {
            oss << " (" << preproc.sourceFiles[0] << ')';
        }
        oss << ":\n" << formattedLog;
        outError = oss.str();
        glDeleteShader(shader);
        return 0;
    }

    return shader;
}

} // namespace

Shader::~Shader() {
    Release();
}

Shader::Shader(Shader&& other) noexcept
    : m_ProgramID(std::exchange(other.m_ProgramID, 0))
    , m_UniformLocations(std::move(other.m_UniformLocations))
{
}

Shader& Shader::operator=(Shader&& other) noexcept {
    if (this != &other) {
        Release();
        m_ProgramID = std::exchange(other.m_ProgramID, 0);
        m_UniformLocations = std::move(other.m_UniformLocations);
    }
    return *this;
}

void Shader::Release() {
    if (m_ProgramID != 0) {
        glDeleteProgram(m_ProgramID);
        m_ProgramID = 0;
    }
    m_UniformLocations.clear();
}

std::optional<Shader> Shader::CreateFromFiles(
    const std::filesystem::path& vertPath,
    const std::filesystem::path& fragPath,
    const ShaderPreprocessOptions& options,
    std::string* outErrorLog)
{
    const auto vertRes = ShaderPreprocessor::PreprocessFile(vertPath, options);
    if (!vertRes.success) {
        if (outErrorLog) {
            *outErrorLog = vertRes.errorMessage;
        }
        Logger::Error("Shader", vertRes.errorMessage);
        return std::nullopt;
    }

    const auto fragRes = ShaderPreprocessor::PreprocessFile(fragPath, options);
    if (!fragRes.success) {
        if (outErrorLog) {
            *outErrorLog = fragRes.errorMessage;
        }
        Logger::Error("Shader", fragRes.errorMessage);
        return std::nullopt;
    }

    return CreateFromPreprocessed(vertRes, fragRes, outErrorLog);
}

std::optional<Shader> Shader::CreateFromSource(
    std::string_view vertSource,
    std::string_view fragSource,
    const std::string& vertName,
    const std::string& fragName,
    const ShaderPreprocessOptions& options,
    std::string* outErrorLog)
{
    const auto vertRes = ShaderPreprocessor::PreprocessSource(vertSource, vertName, {}, options);
    if (!vertRes.success) {
        if (outErrorLog) {
            *outErrorLog = vertRes.errorMessage;
        }
        Logger::Error("Shader", vertRes.errorMessage);
        return std::nullopt;
    }

    const auto fragRes = ShaderPreprocessor::PreprocessSource(fragSource, fragName, {}, options);
    if (!fragRes.success) {
        if (outErrorLog) {
            *outErrorLog = fragRes.errorMessage;
        }
        Logger::Error("Shader", fragRes.errorMessage);
        return std::nullopt;
    }

    return CreateFromPreprocessed(vertRes, fragRes, outErrorLog);
}

std::optional<Shader> Shader::CreateFromPreprocessed(
    const ShaderPreprocessResult& vertResult,
    const ShaderPreprocessResult& fragResult,
    std::string* outErrorLog)
{
    std::string errMsg;
    const GLuint vertShader = CompileStage(GL_VERTEX_SHADER, vertResult, errMsg);
    if (vertShader == 0) {
        if (outErrorLog) {
            *outErrorLog = errMsg;
        }
        Logger::Error("Shader", errMsg);
        return std::nullopt;
    }

    const GLuint fragShader = CompileStage(GL_FRAGMENT_SHADER, fragResult, errMsg);
    if (fragShader == 0) {
        glDeleteShader(vertShader);
        if (outErrorLog) {
            *outErrorLog = errMsg;
        }
        Logger::Error("Shader", errMsg);
        return std::nullopt;
    }

    const GLuint program = glCreateProgram();
    if (program == 0) {
        glDeleteShader(vertShader);
        glDeleteShader(fragShader);
        errMsg = "glCreateProgram() failed";
        if (outErrorLog) {
            *outErrorLog = errMsg;
        }
        Logger::Error("Shader", errMsg);
        return std::nullopt;
    }

    glAttachShader(program, vertShader);
    glAttachShader(program, fragShader);
    glLinkProgram(program);

    glDetachShader(program, vertShader);
    glDetachShader(program, fragShader);
    glDeleteShader(vertShader);
    glDeleteShader(fragShader);

    GLint linked = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (linked == GL_FALSE) {
        const std::string rawLog = QueryProgramInfoLog(program);
        std::ostringstream oss;
        oss << "Shader program link failed";
        if (!vertResult.sourceFiles.empty() && !fragResult.sourceFiles.empty()) {
            oss << " (" << vertResult.sourceFiles[0] << " + " << fragResult.sourceFiles[0] << ')';
        }
        oss << ":\n" << rawLog;
        errMsg = oss.str();
        glDeleteProgram(program);
        if (outErrorLog) {
            *outErrorLog = errMsg;
        }
        Logger::Error("Shader", errMsg);
        return std::nullopt;
    }

    Shader shader;
    shader.m_ProgramID = program;
    return shader;
}

void Shader::Bind() const {
    glUseProgram(m_ProgramID);
}

void Shader::Unbind() {
    glUseProgram(0);
}

GLint Shader::GetUniformLocation(std::string_view name) const {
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

void Shader::SetInt(std::string_view name, int value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniform1i(m_ProgramID, loc, value);
    }
}

void Shader::SetUint(std::string_view name, uint32_t value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniform1ui(m_ProgramID, loc, value);
    }
}

void Shader::SetFloat(std::string_view name, float value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniform1f(m_ProgramID, loc, value);
    }
}

void Shader::SetVec2(std::string_view name, const glm::vec2& value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniform2fv(m_ProgramID, loc, 1, glm::value_ptr(value));
    }
}

void Shader::SetVec3(std::string_view name, const glm::vec3& value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniform3fv(m_ProgramID, loc, 1, glm::value_ptr(value));
    }
}

void Shader::SetVec4(std::string_view name, const glm::vec4& value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniform4fv(m_ProgramID, loc, 1, glm::value_ptr(value));
    }
}

void Shader::SetMat3(std::string_view name, const glm::mat3& value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniformMatrix3fv(m_ProgramID, loc, 1, GL_FALSE, glm::value_ptr(value));
    }
}

void Shader::SetMat4(std::string_view name, const glm::mat4& value) const {
    const GLint loc = GetUniformLocation(name);
    if (loc >= 0) {
        glProgramUniformMatrix4fv(m_ProgramID, loc, 1, GL_FALSE, glm::value_ptr(value));
    }
}

} // namespace RealityTransformer
