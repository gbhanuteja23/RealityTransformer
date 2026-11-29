#include "rhi/VertexArray.h"

#include "core/Logger.h"

#include <utility>

namespace RealityTransformer {

VertexArray::~VertexArray() {
    Release();
}

VertexArray::VertexArray(VertexArray&& other) noexcept
    : m_ID(std::exchange(other.m_ID, 0))
{
}

VertexArray& VertexArray::operator=(VertexArray&& other) noexcept {
    if (this != &other) {
        Release();
        m_ID = std::exchange(other.m_ID, 0);
    }
    return *this;
}

void VertexArray::Release() {
    if (m_ID != 0) {
        glDeleteVertexArrays(1, &m_ID);
        m_ID = 0;
    }
}

std::optional<VertexArray> VertexArray::Create() {
    GLuint id = 0;
    glCreateVertexArrays(1, &id);
    if (id == 0) {
        Logger::Error("VertexArray", "glCreateVertexArrays failed");
        return std::nullopt;
    }
    VertexArray vao;
    vao.m_ID = id;
    return vao;
}

void VertexArray::AttachVertexBuffer(
    uint32_t bindingIndex,
    const VertexBuffer& vbo,
    GLsizei stride,
    std::span<const VertexAttribute> attributes,
    GLintptr offset)
{
    if (m_ID == 0 || !vbo.IsValid()) {
        return;
    }
    glVertexArrayVertexBuffer(m_ID, bindingIndex, vbo.GetID(), offset, stride);
    for (const auto& attr : attributes) {
        glEnableVertexArrayAttrib(m_ID, attr.location);
        glVertexArrayAttribFormat(
            m_ID,
            attr.location,
            static_cast<GLint>(attr.components),
            attr.type,
            attr.normalized ? GL_TRUE : GL_FALSE,
            attr.relativeOffset);
        glVertexArrayAttribBinding(m_ID, attr.location, bindingIndex);
    }
}

void VertexArray::AttachIndexBuffer(const IndexBuffer& ebo) {
    if (m_ID == 0 || !ebo.IsValid()) {
        return;
    }
    glVertexArrayElementBuffer(m_ID, ebo.GetID());
}

void VertexArray::Bind() const {
    glBindVertexArray(m_ID);
}

void VertexArray::Unbind() {
    glBindVertexArray(0);
}

} // namespace RealityTransformer
