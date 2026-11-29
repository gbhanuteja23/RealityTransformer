#pragma once

#include "rhi/Texture2D.h"

#include <glad/gl.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace RealityTransformer {

struct FramebufferAttachmentSpec {
    TextureFormat format = TextureFormat::RGBA8;
    TextureFilter filter = TextureFilter::Linear;
};

struct FramebufferSpec {
    uint32_t width = 1280;
    uint32_t height = 720;
    std::vector<FramebufferAttachmentSpec> colorAttachments = {
        { TextureFormat::RGBA8, TextureFilter::Linear }
    };
    bool hasDepthStencil = true;
    TextureFormat depthFormat = TextureFormat::Depth24Stencil8;
};

class Framebuffer {
public:
    Framebuffer() = default;
    ~Framebuffer();

    Framebuffer(const Framebuffer&) = delete;
    Framebuffer& operator=(const Framebuffer&) = delete;
    Framebuffer(Framebuffer&& other) noexcept;
    Framebuffer& operator=(Framebuffer&& other) noexcept;

    static std::optional<Framebuffer> Create(const FramebufferSpec& spec);

    void Resize(uint32_t width, uint32_t height);
    void Bind() const;
    static void Unbind();

    const Texture2D& GetColorAttachment(size_t index = 0) const;
    GLuint GetColorAttachmentID(size_t index = 0) const;
    const Texture2D* GetDepthAttachment() const noexcept;

    GLuint GetID() const noexcept { return m_ID; }
    uint32_t GetWidth() const noexcept { return m_Spec.width; }
    uint32_t GetHeight() const noexcept { return m_Spec.height; }
    bool IsComplete() const;
    bool IsValid() const noexcept { return m_ID != 0; }
    explicit operator bool() const noexcept { return IsValid(); }

private:
    bool Build();
    void Release();

    GLuint m_ID = 0;
    FramebufferSpec m_Spec{};
    std::vector<Texture2D> m_ColorAttachments;
    std::optional<Texture2D> m_DepthAttachment;
};

} // namespace RealityTransformer
