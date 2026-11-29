#include "rhi/Framebuffer.h"

#include "core/Logger.h"

#include <sstream>
#include <utility>

namespace RealityTransformer {

Framebuffer::~Framebuffer() {
    Release();
}

Framebuffer::Framebuffer(Framebuffer&& other) noexcept
    : m_ID(std::exchange(other.m_ID, 0))
    , m_Spec(std::move(other.m_Spec))
    , m_ColorAttachments(std::move(other.m_ColorAttachments))
    , m_DepthAttachment(std::move(other.m_DepthAttachment))
{
}

Framebuffer& Framebuffer::operator=(Framebuffer&& other) noexcept {
    if (this != &other) {
        Release();
        m_ID = std::exchange(other.m_ID, 0);
        m_Spec = std::move(other.m_Spec);
        m_ColorAttachments = std::move(other.m_ColorAttachments);
        m_DepthAttachment = std::move(other.m_DepthAttachment);
    }
    return *this;
}

void Framebuffer::Release() {
    m_ColorAttachments.clear();
    m_DepthAttachment.reset();
    if (m_ID != 0) {
        glDeleteFramebuffers(1, &m_ID);
        m_ID = 0;
    }
}

bool Framebuffer::Build() {
    if (m_Spec.width == 0 || m_Spec.height == 0) {
        Logger::Error("Framebuffer", "Cannot create framebuffer with zero dimensions");
        return false;
    }

    GLint maxFbWidth = 0;
    GLint maxFbHeight = 0;
    glGetIntegerv(GL_MAX_FRAMEBUFFER_WIDTH, &maxFbWidth);
    glGetIntegerv(GL_MAX_FRAMEBUFFER_HEIGHT, &maxFbHeight);
    if (maxFbWidth <= 0 || maxFbHeight <= 0 ||
        m_Spec.width > static_cast<uint32_t>(maxFbWidth) ||
        m_Spec.height > static_cast<uint32_t>(maxFbHeight)) {
        std::ostringstream oss;
        oss << "Framebuffer dimensions (" << m_Spec.width << "x" << m_Spec.height
            << ") exceed GL_MAX_FRAMEBUFFER_WIDTH/HEIGHT ("
            << maxFbWidth << "x" << maxFbHeight << ")";
        Logger::Error("Framebuffer", oss.str());
        return false;
    }

    GLint maxColorAttachments = 0;
    glGetIntegerv(GL_MAX_COLOR_ATTACHMENTS, &maxColorAttachments);
    if (maxColorAttachments <= 0 ||
        m_Spec.colorAttachments.size() > static_cast<size_t>(maxColorAttachments)) {
        std::ostringstream oss;
        oss << "Color attachment count (" << m_Spec.colorAttachments.size()
            << ") exceeds GL_MAX_COLOR_ATTACHMENTS (" << maxColorAttachments << ")";
        Logger::Error("Framebuffer", oss.str());
        return false;
    }

    if (!m_Spec.colorAttachments.empty()) {
        GLint maxDrawBuffers = 0;
        glGetIntegerv(GL_MAX_DRAW_BUFFERS, &maxDrawBuffers);
        if (maxDrawBuffers <= 0 ||
            m_Spec.colorAttachments.size() > static_cast<size_t>(maxDrawBuffers)) {
            std::ostringstream oss;
            oss << "Color attachment count (" << m_Spec.colorAttachments.size()
                << ") exceeds GL_MAX_DRAW_BUFFERS (" << maxDrawBuffers << ")";
            Logger::Error("Framebuffer", oss.str());
            return false;
        }
    }

    glCreateFramebuffers(1, &m_ID);
    if (m_ID == 0) {
        Logger::Error("Framebuffer", "glCreateFramebuffers failed");
        return false;
    }

    m_ColorAttachments.clear();
    m_ColorAttachments.reserve(m_Spec.colorAttachments.size());
    std::vector<GLenum> drawBuffers;
    drawBuffers.reserve(m_Spec.colorAttachments.size());

    for (size_t i = 0; i < m_Spec.colorAttachments.size(); ++i) {
        const auto& attSpec = m_Spec.colorAttachments[i];
        TextureSpec texSpec;
        texSpec.width = m_Spec.width;
        texSpec.height = m_Spec.height;
        texSpec.format = attSpec.format;
        texSpec.minFilter = attSpec.filter;
        texSpec.magFilter = (attSpec.filter == TextureFilter::Nearest)
            ? TextureFilter::Nearest
            : TextureFilter::Linear;
        texSpec.wrap = TextureWrap::ClampToEdge;
        texSpec.generateMipmaps = false;

        auto tex = Texture2D::Create(texSpec);
        if (!tex.has_value()) {
            Release();
            return false;
        }
        const GLenum attachment = static_cast<GLenum>(GL_COLOR_ATTACHMENT0 + i);
        glNamedFramebufferTexture(m_ID, attachment, tex->GetID(), 0);
        drawBuffers.push_back(attachment);
        m_ColorAttachments.push_back(std::move(*tex));
    }

    if (!drawBuffers.empty()) {
        glNamedFramebufferDrawBuffers(
            m_ID,
            static_cast<GLsizei>(drawBuffers.size()),
            drawBuffers.data());
    } else {
        glNamedFramebufferDrawBuffer(m_ID, GL_NONE);
        glNamedFramebufferReadBuffer(m_ID, GL_NONE);
    }

    m_DepthAttachment.reset();
    if (m_Spec.hasDepthStencil) {
        TextureSpec depthSpec;
        depthSpec.width = m_Spec.width;
        depthSpec.height = m_Spec.height;
        depthSpec.format = m_Spec.depthFormat;
        depthSpec.minFilter = TextureFilter::Nearest;
        depthSpec.magFilter = TextureFilter::Nearest;
        depthSpec.wrap = TextureWrap::ClampToEdge;
        depthSpec.generateMipmaps = false;

        m_DepthAttachment = Texture2D::Create(depthSpec);
        if (!m_DepthAttachment.has_value()) {
            Release();
            return false;
        }
        glNamedFramebufferTexture(
            m_ID,
            GL_DEPTH_STENCIL_ATTACHMENT,
            m_DepthAttachment->GetID(),
            0);
    }

    const GLenum status = glCheckNamedFramebufferStatus(m_ID, GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        std::ostringstream oss;
        oss << "Framebuffer incomplete (status=0x" << std::hex << status << std::dec << ")";
        Logger::Error("Framebuffer", oss.str());
        Release();
        return false;
    }

    return true;
}

std::optional<Framebuffer> Framebuffer::Create(const FramebufferSpec& spec) {
    Framebuffer fb;
    fb.m_Spec = spec;
    if (!fb.Build()) {
        return std::nullopt;
    }
    return fb;
}

void Framebuffer::Resize(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) {
        return;
    }
    if (m_ID != 0 && m_Spec.width == width && m_Spec.height == height) {
        return;
    }
    FramebufferSpec newSpec = m_Spec;
    newSpec.width = width;
    newSpec.height = height;
    auto rebuilt = Create(newSpec);
    if (!rebuilt.has_value()) {
        return;
    }
    *this = std::move(*rebuilt);
}

void Framebuffer::Bind() const {
    if (m_ID == 0) {
        return;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, m_ID);
    glViewport(0, 0, static_cast<GLsizei>(m_Spec.width), static_cast<GLsizei>(m_Spec.height));
}

void Framebuffer::Unbind() {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

const Texture2D& Framebuffer::GetColorAttachment(size_t index) const {
    return m_ColorAttachments.at(index);
}

GLuint Framebuffer::GetColorAttachmentID(size_t index) const {
    if (index >= m_ColorAttachments.size()) {
        return 0;
    }
    return m_ColorAttachments[index].GetID();
}

const Texture2D* Framebuffer::GetDepthAttachment() const noexcept {
    return m_DepthAttachment.has_value() ? &(*m_DepthAttachment) : nullptr;
}

bool Framebuffer::IsComplete() const {
    if (m_ID == 0) {
        return false;
    }
    return glCheckNamedFramebufferStatus(m_ID, GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
}

} // namespace RealityTransformer
