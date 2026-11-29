#include "renderer/DisplayPass.h"

#include "core/Logger.h"

#include <glad/gl.h>

#include <algorithm>

namespace RealityTransformer {

std::optional<DisplayPass> DisplayPass::Create(
    uint32_t width,
    uint32_t height,
    const std::filesystem::path& shadersDir)
{
    const uint32_t safeW = std::max(width, 1u);
    const uint32_t safeH = std::max(height, 1u);

    const std::filesystem::path postDir = shadersDir / "post";
    std::string err;
    auto sh = Shader::CreateFromFiles(postDir / "fullscreen.vert", postDir / "display_tonemap.frag", {}, &err);
    if (!sh || !sh->IsValid()) {
        Logger::Error("DisplayPass", "Failed to compile display_tonemap shader: " + err);
        return std::nullopt;
    }

    FramebufferSpec fbSpec;
    fbSpec.width = safeW;
    fbSpec.height = safeH;
    fbSpec.colorAttachments = { { TextureFormat::RGBA8, TextureFilter::Linear } };
    fbSpec.hasDepthStencil = false;

    auto fbo = Framebuffer::Create(fbSpec);
    auto emptyVAO = VertexArray::Create();
    if (!fbo || !fbo->IsComplete() || !emptyVAO) {
        Logger::Error("DisplayPass", "Failed to allocate DisplayPass FBO/VAO");
        return std::nullopt;
    }

    DisplayPass pass;
    pass.m_Shader = std::move(*sh);
    pass.m_Framebuffer = std::move(*fbo);
    pass.m_EmptyVAO = std::move(*emptyVAO);
    pass.m_Width = safeW;
    pass.m_Height = safeH;
    pass.m_ZeroSized = (width == 0u || height == 0u);
    return pass;
}

void DisplayPass::Resize(uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) {
        m_ZeroSized = true;
        return;
    }
    m_ZeroSized = false;
    if (width == m_Width && height == m_Height) {
        return;
    }
    // Keep the previous framebuffer/texture alive across the current frame so any ImGui
    // draw list recorded prior to Resize() can still bind it cleanly during EndFrame().
    FramebufferSpec fbSpec;
    fbSpec.width = width;
    fbSpec.height = height;
    fbSpec.colorAttachments = { { TextureFormat::RGBA8, TextureFilter::Linear } };
    fbSpec.hasDepthStencil = false;

    auto newFbo = Framebuffer::Create(fbSpec);
    if (!newFbo || !newFbo->IsComplete()) {
        Logger::Error("DisplayPass", "Failed to resize DisplayPass FBO");
        return;
    }
    m_RetiredFramebuffer = std::move(m_Framebuffer);
    m_Framebuffer = std::move(*newFbo);
    m_Width = width;
    m_Height = height;
}

void DisplayPass::Render(const Texture2D& inputTex, DisplayMode mode, float exposure) {
    if (!IsValid() || m_ZeroSized) {
        return;
    }

    const int modeVal = (static_cast<uint32_t>(mode) <= static_cast<uint32_t>(DisplayMode::BVHHeatmap))
        ? static_cast<int>(mode)
        : static_cast<int>(DisplayMode::ToneMapped);

    m_Framebuffer.Bind();
    glViewport(0, 0, static_cast<GLsizei>(m_Width), static_cast<GLsizei>(m_Height));
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);

    m_Shader.Bind();
    m_Shader.SetInt("u_InputTex", 0);
    m_Shader.SetInt("u_DisplayMode", modeVal);
    m_Shader.SetFloat("u_Exposure", exposure);

    if (inputTex.IsValid()) {
        inputTex.Bind(0);
        m_Shader.SetInt("u_HasInput", 1);
    } else {
        glBindTextureUnit(0, 0);
        m_Shader.SetInt("u_HasInput", 0);
    }

    m_EmptyVAO.Bind();
    glDrawArrays(GL_TRIANGLES, 0, 3);

    // Restore clean GL state
    glBindTextureUnit(0, 0);
    VertexArray::Unbind();
    Shader::Unbind();
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
    Framebuffer::Unbind();
}

const Texture2D& DisplayPass::GetOutputTexture() const {
    return m_Framebuffer.GetColorAttachment(0);
}

} // namespace RealityTransformer
