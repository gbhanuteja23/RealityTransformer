#pragma once

#include "rhi/Buffer.h"

#include <glad/gl.h>

#include <cstdint>
#include <optional>
#include <span>

namespace RealityTransformer {

struct VertexAttribute {
    uint32_t location = 0;
    uint32_t components = 3;
    GLenum type = GL_FLOAT;
    bool normalized = false;
    uint32_t relativeOffset = 0;
};

class VertexArray {
public:
    VertexArray() = default;
    ~VertexArray();

    VertexArray(const VertexArray&) = delete;
    VertexArray& operator=(const VertexArray&) = delete;
    VertexArray(VertexArray&& other) noexcept;
    VertexArray& operator=(VertexArray&& other) noexcept;

    static std::optional<VertexArray> Create();

    void AttachVertexBuffer(
        uint32_t bindingIndex,
        const VertexBuffer& vbo,
        GLsizei stride,
        std::span<const VertexAttribute> attributes,
        GLintptr offset = 0);

    void AttachIndexBuffer(const IndexBuffer& ebo);

    void Bind() const;
    static void Unbind();

    GLuint GetID() const noexcept { return m_ID; }
    bool IsValid() const noexcept { return m_ID != 0; }
    explicit operator bool() const noexcept { return IsValid(); }

private:
    void Release();

    GLuint m_ID = 0;
};

} // namespace RealityTransformer
