#include "rhi/Buffer.h"

#include "core/Logger.h"

#include <algorithm>
#include <utility>

namespace RealityTransformer {

namespace {

GLenum ToGLUsage(BufferUsage usage) noexcept {
    switch (usage) {
        case BufferUsage::Static:  return GL_STATIC_DRAW;
        case BufferUsage::Dynamic: return GL_DYNAMIC_DRAW;
        case BufferUsage::Stream:  return GL_STREAM_DRAW;
    }
    return GL_STATIC_DRAW;
}

} // namespace

// -----------------------------------------------------------------------------
// VertexBuffer
// -----------------------------------------------------------------------------

VertexBuffer::~VertexBuffer() {
    Release();
}

VertexBuffer::VertexBuffer(VertexBuffer&& other) noexcept
    : m_ID(std::exchange(other.m_ID, 0))
    , m_SizeBytes(std::exchange(other.m_SizeBytes, 0))
    , m_Usage(other.m_Usage)
{
}

VertexBuffer& VertexBuffer::operator=(VertexBuffer&& other) noexcept {
    if (this != &other) {
        Release();
        m_ID = std::exchange(other.m_ID, 0);
        m_SizeBytes = std::exchange(other.m_SizeBytes, 0);
        m_Usage = other.m_Usage;
    }
    return *this;
}

void VertexBuffer::Release() {
    if (m_ID != 0) {
        glDeleteBuffers(1, &m_ID);
        m_ID = 0;
        m_SizeBytes = 0;
    }
}

std::optional<VertexBuffer> VertexBuffer::Create(std::span<const std::byte> data, BufferUsage usage) {
    GLuint id = 0;
    glCreateBuffers(1, &id);
    if (id == 0) {
        Logger::Error("VertexBuffer", "glCreateBuffers failed");
        return std::nullopt;
    }

    const size_t allocSize = std::max<size_t>(data.size_bytes(), 4);
    const void* ptr = data.empty() ? nullptr : data.data();
    glNamedBufferData(id, static_cast<GLsizeiptr>(allocSize), ptr, ToGLUsage(usage));

    VertexBuffer vbo;
    vbo.m_ID = id;
    vbo.m_SizeBytes = data.size_bytes();
    vbo.m_Usage = usage;
    return vbo;
}

std::optional<VertexBuffer> VertexBuffer::CreateEmpty(size_t sizeBytes, BufferUsage usage) {
    GLuint id = 0;
    glCreateBuffers(1, &id);
    if (id == 0) {
        Logger::Error("VertexBuffer", "glCreateBuffers failed");
        return std::nullopt;
    }

    const size_t allocSize = std::max<size_t>(sizeBytes, 4);
    glNamedBufferData(id, static_cast<GLsizeiptr>(allocSize), nullptr, ToGLUsage(usage));

    VertexBuffer vbo;
    vbo.m_ID = id;
    vbo.m_SizeBytes = sizeBytes;
    vbo.m_Usage = usage;
    return vbo;
}

void VertexBuffer::SetData(std::span<const std::byte> data, BufferUsage usage) {
    if (m_ID == 0) {
        return;
    }
    m_Usage = usage;
    const size_t allocSize = std::max<size_t>(data.size_bytes(), 4);
    const void* ptr = data.empty() ? nullptr : data.data();
    glNamedBufferData(m_ID, static_cast<GLsizeiptr>(allocSize), ptr, ToGLUsage(usage));
    m_SizeBytes = data.size_bytes();
}

void VertexBuffer::UpdateSubData(size_t offset, std::span<const std::byte> data) {
    if (m_ID == 0 || data.empty()) {
        return;
    }
    if (offset > m_SizeBytes || data.size_bytes() > m_SizeBytes - offset) {
        Logger::Error("VertexBuffer", "UpdateSubData out of bounds");
        return;
    }
    glNamedBufferSubData(
        m_ID,
        static_cast<GLintptr>(offset),
        static_cast<GLsizeiptr>(data.size_bytes()),
        data.data());
}

// -----------------------------------------------------------------------------
// IndexBuffer
// -----------------------------------------------------------------------------

IndexBuffer::~IndexBuffer() {
    Release();
}

IndexBuffer::IndexBuffer(IndexBuffer&& other) noexcept
    : m_ID(std::exchange(other.m_ID, 0))
    , m_Count(std::exchange(other.m_Count, 0))
{
}

IndexBuffer& IndexBuffer::operator=(IndexBuffer&& other) noexcept {
    if (this != &other) {
        Release();
        m_ID = std::exchange(other.m_ID, 0);
        m_Count = std::exchange(other.m_Count, 0);
    }
    return *this;
}

void IndexBuffer::Release() {
    if (m_ID != 0) {
        glDeleteBuffers(1, &m_ID);
        m_ID = 0;
        m_Count = 0;
    }
}

std::optional<IndexBuffer> IndexBuffer::Create(std::span<const uint32_t> indices, BufferUsage usage) {
    GLuint id = 0;
    glCreateBuffers(1, &id);
    if (id == 0) {
        Logger::Error("IndexBuffer", "glCreateBuffers failed");
        return std::nullopt;
    }

    const size_t sizeBytes = indices.size_bytes();
    const size_t allocSize = std::max<size_t>(sizeBytes, 4);
    const void* ptr = indices.empty() ? nullptr : indices.data();
    glNamedBufferData(id, static_cast<GLsizeiptr>(allocSize), ptr, ToGLUsage(usage));

    IndexBuffer ebo;
    ebo.m_ID = id;
    ebo.m_Count = static_cast<uint32_t>(indices.size());
    return ebo;
}

// -----------------------------------------------------------------------------
// ShaderStorageBuffer (SSBO)
// -----------------------------------------------------------------------------

ShaderStorageBuffer::~ShaderStorageBuffer() {
    Release();
}

ShaderStorageBuffer::ShaderStorageBuffer(ShaderStorageBuffer&& other) noexcept
    : m_ID(std::exchange(other.m_ID, 0))
    , m_SizeBytes(std::exchange(other.m_SizeBytes, 0))
    , m_Usage(other.m_Usage)
{
}

ShaderStorageBuffer& ShaderStorageBuffer::operator=(ShaderStorageBuffer&& other) noexcept {
    if (this != &other) {
        Release();
        m_ID = std::exchange(other.m_ID, 0);
        m_SizeBytes = std::exchange(other.m_SizeBytes, 0);
        m_Usage = other.m_Usage;
    }
    return *this;
}

void ShaderStorageBuffer::Release() {
    if (m_ID != 0) {
        glDeleteBuffers(1, &m_ID);
        m_ID = 0;
        m_SizeBytes = 0;
    }
}

std::optional<ShaderStorageBuffer> ShaderStorageBuffer::Create(
    size_t sizeBytes,
    const void* data,
    BufferUsage usage)
{
    GLuint id = 0;
    glCreateBuffers(1, &id);
    if (id == 0) {
        Logger::Error("SSBO", "glCreateBuffers failed");
        return std::nullopt;
    }

    const size_t allocSize = std::max<size_t>(sizeBytes, 4);
    glNamedBufferData(id, static_cast<GLsizeiptr>(allocSize), sizeBytes > 0 ? data : nullptr, ToGLUsage(usage));

    ShaderStorageBuffer ssbo;
    ssbo.m_ID = id;
    ssbo.m_SizeBytes = sizeBytes;
    ssbo.m_Usage = usage;
    return ssbo;
}

void ShaderStorageBuffer::Upload(std::span<const std::byte> data) {
    if (m_ID == 0) {
        return;
    }
    if (data.size_bytes() == m_SizeBytes && m_SizeBytes > 0 && !data.empty()) {
        glNamedBufferSubData(
            m_ID,
            0,
            static_cast<GLsizeiptr>(data.size_bytes()),
            data.data());
    } else {
        const size_t allocSize = std::max<size_t>(data.size_bytes(), 4);
        const void* ptr = data.empty() ? nullptr : data.data();
        glNamedBufferData(m_ID, static_cast<GLsizeiptr>(allocSize), ptr, ToGLUsage(m_Usage));
        m_SizeBytes = data.size_bytes();
    }
}

void ShaderStorageBuffer::UpdateSubData(size_t offset, std::span<const std::byte> data) {
    if (m_ID == 0 || data.empty()) {
        return;
    }
    if (offset > m_SizeBytes || data.size_bytes() > m_SizeBytes - offset) {
        Logger::Error("SSBO", "UpdateSubData out of bounds");
        return;
    }
    glNamedBufferSubData(
        m_ID,
        static_cast<GLintptr>(offset),
        static_cast<GLsizeiptr>(data.size_bytes()),
        data.data());
}

bool ShaderStorageBuffer::ReadBack(size_t offset, size_t sizeBytes, void* outData) const {
    if (m_ID == 0 || outData == nullptr || sizeBytes == 0) {
        return false;
    }
    if (offset > m_SizeBytes || sizeBytes > m_SizeBytes - offset) {
        Logger::Error("SSBO", "ReadBack out of bounds");
        return false;
    }
    glGetNamedBufferSubData(
        m_ID,
        static_cast<GLintptr>(offset),
        static_cast<GLsizeiptr>(sizeBytes),
        outData);
    return true;
}

void ShaderStorageBuffer::BindBase(uint32_t binding) const {
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding, m_ID);
}

void ShaderStorageBuffer::BindRange(uint32_t binding, size_t offset, size_t sizeBytes) const {
    if (m_ID == 0 || sizeBytes == 0 || offset > m_SizeBytes || sizeBytes > m_SizeBytes - offset) {
        Logger::Error("SSBO", "BindRange out of bounds");
        return;
    }
    glBindBufferRange(
        GL_SHADER_STORAGE_BUFFER,
        binding,
        m_ID,
        static_cast<GLintptr>(offset),
        static_cast<GLsizeiptr>(sizeBytes));
}

// -----------------------------------------------------------------------------
// UniformBuffer (UBO)
// -----------------------------------------------------------------------------

UniformBuffer::~UniformBuffer() {
    Release();
}

UniformBuffer::UniformBuffer(UniformBuffer&& other) noexcept
    : m_ID(std::exchange(other.m_ID, 0))
    , m_SizeBytes(std::exchange(other.m_SizeBytes, 0))
    , m_Usage(other.m_Usage)
{
}

UniformBuffer& UniformBuffer::operator=(UniformBuffer&& other) noexcept {
    if (this != &other) {
        Release();
        m_ID = std::exchange(other.m_ID, 0);
        m_SizeBytes = std::exchange(other.m_SizeBytes, 0);
        m_Usage = other.m_Usage;
    }
    return *this;
}

void UniformBuffer::Release() {
    if (m_ID != 0) {
        glDeleteBuffers(1, &m_ID);
        m_ID = 0;
        m_SizeBytes = 0;
    }
}

std::optional<UniformBuffer> UniformBuffer::Create(
    size_t sizeBytes,
    const void* data,
    BufferUsage usage)
{
    GLuint id = 0;
    glCreateBuffers(1, &id);
    if (id == 0) {
        Logger::Error("UBO", "glCreateBuffers failed");
        return std::nullopt;
    }

    const size_t allocSize = std::max<size_t>(sizeBytes, 4);
    glNamedBufferData(id, static_cast<GLsizeiptr>(allocSize), sizeBytes > 0 ? data : nullptr, ToGLUsage(usage));

    UniformBuffer ubo;
    ubo.m_ID = id;
    ubo.m_SizeBytes = sizeBytes;
    ubo.m_Usage = usage;
    return ubo;
}

void UniformBuffer::Upload(std::span<const std::byte> data) {
    if (m_ID == 0) {
        return;
    }
    if (data.size_bytes() == m_SizeBytes && m_SizeBytes > 0 && !data.empty()) {
        glNamedBufferSubData(
            m_ID,
            0,
            static_cast<GLsizeiptr>(data.size_bytes()),
            data.data());
    } else {
        const size_t allocSize = std::max<size_t>(data.size_bytes(), 4);
        const void* ptr = data.empty() ? nullptr : data.data();
        glNamedBufferData(m_ID, static_cast<GLsizeiptr>(allocSize), ptr, ToGLUsage(m_Usage));
        m_SizeBytes = data.size_bytes();
    }
}

void UniformBuffer::UpdateSubData(size_t offset, std::span<const std::byte> data) {
    if (m_ID == 0 || data.empty()) {
        return;
    }
    if (offset > m_SizeBytes || data.size_bytes() > m_SizeBytes - offset) {
        Logger::Error("UBO", "UpdateSubData out of bounds");
        return;
    }
    glNamedBufferSubData(
        m_ID,
        static_cast<GLintptr>(offset),
        static_cast<GLsizeiptr>(data.size_bytes()),
        data.data());
}

void UniformBuffer::BindBase(uint32_t binding) const {
    glBindBufferBase(GL_UNIFORM_BUFFER, binding, m_ID);
}

} // namespace RealityTransformer
