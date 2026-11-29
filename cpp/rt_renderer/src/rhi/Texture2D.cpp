#include "rhi/Texture2D.h"

#include "core/Logger.h"
#include "rhi/GLCheck.h"

#include <stb/stb_image.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <utility>

namespace RealityTransformer {

namespace {

struct GLFormatInfo {
    GLenum internalFormat;
    GLenum uploadFormat;
    GLenum uploadType;
};

GLFormatInfo ToGLFormatInfo(TextureFormat format) noexcept {
    switch (format) {
        case TextureFormat::RGBA8:           return { GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE };
        case TextureFormat::RGBA16F:         return { GL_RGBA16F, GL_RGBA, GL_FLOAT };
        case TextureFormat::RGBA32F:         return { GL_RGBA32F, GL_RGBA, GL_FLOAT };
        case TextureFormat::R32F:            return { GL_R32F, GL_RED, GL_FLOAT };
        case TextureFormat::SRGB8_ALPHA8:    return { GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE };
        case TextureFormat::R8:              return { GL_R8, GL_RED, GL_UNSIGNED_BYTE };
        case TextureFormat::RGB8:            return { GL_RGB8, GL_RGB, GL_UNSIGNED_BYTE };
        case TextureFormat::Depth24Stencil8: return { GL_DEPTH24_STENCIL8, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8 };
    }
    return { GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE };
}

GLint ToGLFilter(TextureFilter filter, bool isMinFilter) noexcept {
    switch (filter) {
        case TextureFilter::Nearest:
            return GL_NEAREST;
        case TextureFilter::Linear:
            return GL_LINEAR;
        case TextureFilter::LinearMipmapLinear:
            return isMinFilter ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR;
    }
    return GL_LINEAR;
}

GLint ToGLWrap(TextureWrap wrap) noexcept {
    switch (wrap) {
        case TextureWrap::Repeat:        return GL_REPEAT;
        case TextureWrap::ClampToEdge:   return GL_CLAMP_TO_EDGE;
        case TextureWrap::ClampToBorder: return GL_CLAMP_TO_BORDER;
    }
    return GL_CLAMP_TO_EDGE;
}

GLsizei ComputeMipLevels(uint32_t width, uint32_t height) noexcept {
    const uint32_t maxDim = std::max(width, height);
    if (maxDim <= 1) {
        return 1;
    }
    return 1 + static_cast<GLsizei>(std::floor(std::log2(static_cast<double>(maxDim))));
}

} // namespace

Texture2D::~Texture2D() {
    Release();
}

Texture2D::Texture2D(Texture2D&& other) noexcept
    : m_ID(std::exchange(other.m_ID, 0))
    , m_Spec(other.m_Spec)
    , m_InternalFormat(other.m_InternalFormat)
    , m_DefaultUploadFormat(other.m_DefaultUploadFormat)
    , m_DefaultUploadType(other.m_DefaultUploadType)
    , m_MipLevels(other.m_MipLevels)
{
}

Texture2D& Texture2D::operator=(Texture2D&& other) noexcept {
    if (this != &other) {
        Release();
        m_ID = std::exchange(other.m_ID, 0);
        m_Spec = other.m_Spec;
        m_InternalFormat = other.m_InternalFormat;
        m_DefaultUploadFormat = other.m_DefaultUploadFormat;
        m_DefaultUploadType = other.m_DefaultUploadType;
        m_MipLevels = other.m_MipLevels;
    }
    return *this;
}

void Texture2D::Release() {
    if (m_ID != 0) {
        glDeleteTextures(1, &m_ID);
        m_ID = 0;
    }
}

bool Texture2D::AllocateStorage() {
    if (m_Spec.width == 0 || m_Spec.height == 0) {
        Logger::Error("Texture2D", "Cannot allocate texture with zero dimension");
        return false;
    }

    GLint maxTextureSize = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTextureSize);
    if (maxTextureSize <= 0 ||
        m_Spec.width > static_cast<uint32_t>(maxTextureSize) ||
        m_Spec.height > static_cast<uint32_t>(maxTextureSize)) {
        std::ostringstream oss;
        oss << "Texture dimensions (" << m_Spec.width << "x" << m_Spec.height
            << ") exceed GL_MAX_TEXTURE_SIZE (" << maxTextureSize << ")";
        Logger::Error("Texture2D", oss.str());
        return false;
    }

    const GLFormatInfo fmt = ToGLFormatInfo(m_Spec.format);
    m_InternalFormat = fmt.internalFormat;
    m_DefaultUploadFormat = fmt.uploadFormat;
    m_DefaultUploadType = fmt.uploadType;
    m_MipLevels = (m_Spec.generateMipmaps && m_Spec.format != TextureFormat::Depth24Stencil8)
        ? ComputeMipLevels(m_Spec.width, m_Spec.height)
        : 1;

    // Drain any prior unrelated GL errors so storageErr reflects glTextureStorage2D specifically.
    GLCheck::ClearErrors();

    glCreateTextures(GL_TEXTURE_2D, 1, &m_ID);
    if (m_ID == 0) {
        Logger::Error("Texture2D", "glCreateTextures failed");
        return false;
    }

    glTextureStorage2D(
        m_ID,
        m_MipLevels,
        m_InternalFormat,
        static_cast<GLsizei>(m_Spec.width),
        static_cast<GLsizei>(m_Spec.height));

    const GLenum storageErr = glGetError();
    if (storageErr != GL_NO_ERROR) {
        GLCheck::ClearErrors();
        std::ostringstream oss;
        oss << "glTextureStorage2D failed (" << GLCheck::ErrorToString(storageErr)
            << ", 0x" << std::hex << storageErr << std::dec
            << ") for " << m_Spec.width << "x" << m_Spec.height;
        Logger::Error("Texture2D", oss.str());
        Release();
        return false;
    }

    const TextureFilter minFilter = (m_MipLevels == 1 && m_Spec.minFilter == TextureFilter::LinearMipmapLinear)
        ? TextureFilter::Linear
        : m_Spec.minFilter;

    glTextureParameteri(m_ID, GL_TEXTURE_MIN_FILTER, ToGLFilter(minFilter, true));
    glTextureParameteri(m_ID, GL_TEXTURE_MAG_FILTER, ToGLFilter(m_Spec.magFilter, false));
    const GLint wrapGL = ToGLWrap(m_Spec.wrap);
    glTextureParameteri(m_ID, GL_TEXTURE_WRAP_S, wrapGL);
    glTextureParameteri(m_ID, GL_TEXTURE_WRAP_T, wrapGL);
    return true;
}

std::optional<Texture2D> Texture2D::Create(const TextureSpec& spec, const void* initialData) {
    Texture2D tex;
    tex.m_Spec = spec;
    if (!tex.AllocateStorage()) {
        return std::nullopt;
    }
    if (initialData != nullptr) {
        tex.SetData(initialData);
    }
    return tex;
}

std::optional<Texture2D> Texture2D::Create(
    uint32_t width,
    uint32_t height,
    TextureFormat format,
    TextureFilter filter)
{
    TextureSpec spec;
    spec.width = width;
    spec.height = height;
    spec.format = format;
    spec.minFilter = filter;
    spec.magFilter = (filter == TextureFilter::Nearest) ? TextureFilter::Nearest : TextureFilter::Linear;
    spec.wrap = TextureWrap::ClampToEdge;
    spec.generateMipmaps = (filter == TextureFilter::LinearMipmapLinear);
    return Create(spec, nullptr);
}

std::optional<Texture2D> Texture2D::LoadFromFile(
    const std::filesystem::path& path,
    bool srgb,
    bool flipVertically,
    TextureFilter filter)
{
    stbi_set_flip_vertically_on_load(flipVertically ? 1 : 0);

    const std::string pathStr = path.string();
    int width = 0;
    int height = 0;
    int channels = 0;
    unsigned char* pixels = stbi_load(pathStr.c_str(), &width, &height, &channels, 0);
    if (!pixels || width <= 0 || height <= 0) {
        std::ostringstream oss;
        oss << "Failed to load texture '" << pathStr << "': "
            << (stbi_failure_reason() ? stbi_failure_reason() : "unknown error");
        Logger::Error("Texture2D", oss.str());
        if (pixels) {
            stbi_image_free(pixels);
        }
        return std::nullopt;
    }

    TextureFormat format = TextureFormat::RGBA8;
    if (channels == 1) {
        format = TextureFormat::R8;
    } else if (channels == 2 || (channels == 3 && srgb)) {
        // Promote 2-channel or sRGB 3-channel images cleanly to 4-channel RGBA8 / SRGB8_ALPHA8.
        stbi_image_free(pixels);
        int rw = 0;
        int rh = 0;
        int rc = 0;
        pixels = stbi_load(pathStr.c_str(), &rw, &rh, &rc, 4);
        if (!pixels) {
            Logger::Error("Texture2D", "Failed to reload texture as 4-channel: " + pathStr);
            return std::nullopt;
        }
        width = rw;
        height = rh;
        format = srgb ? TextureFormat::SRGB8_ALPHA8 : TextureFormat::RGBA8;
    } else if (channels == 3) {
        format = TextureFormat::RGB8;
    } else if (channels == 4) {
        format = srgb ? TextureFormat::SRGB8_ALPHA8 : TextureFormat::RGBA8;
    } else {
        stbi_image_free(pixels);
        std::ostringstream oss;
        oss << "Unsupported channel count (" << channels << ") in texture: " << pathStr;
        Logger::Error("Texture2D", oss.str());
        return std::nullopt;
    }

    TextureSpec spec;
    spec.width = static_cast<uint32_t>(width);
    spec.height = static_cast<uint32_t>(height);
    spec.format = format;
    spec.minFilter = filter;
    spec.magFilter = (filter == TextureFilter::Nearest) ? TextureFilter::Nearest : TextureFilter::Linear;
    spec.wrap = TextureWrap::Repeat;
    spec.generateMipmaps = (filter == TextureFilter::LinearMipmapLinear);

    auto tex = Create(spec, pixels);
    stbi_image_free(pixels);
    return tex;
}

void Texture2D::Resize(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) {
        return;
    }
    if (m_ID != 0 && m_Spec.width == width && m_Spec.height == height) {
        return;
    }
    TextureSpec newSpec = m_Spec;
    newSpec.width = width;
    newSpec.height = height;
    auto resized = Create(newSpec);
    if (!resized.has_value()) {
        return;
    }
    *this = std::move(*resized);
}

void Texture2D::SetData(const void* data, GLenum uploadFormat, GLenum uploadType) {
    if (m_ID == 0 || data == nullptr) {
        return;
    }

    const GLenum fmt = (uploadFormat != 0) ? uploadFormat : m_DefaultUploadFormat;
    const GLenum type = (uploadType != 0) ? uploadType : m_DefaultUploadType;

    GLint prevAlignment = 4;
    glGetIntegerv(GL_UNPACK_ALIGNMENT, &prevAlignment);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    glTextureSubImage2D(
        m_ID,
        0,
        0,
        0,
        static_cast<GLsizei>(m_Spec.width),
        static_cast<GLsizei>(m_Spec.height),
        fmt,
        type,
        data);

    glPixelStorei(GL_UNPACK_ALIGNMENT, prevAlignment);

    if (m_MipLevels > 1) {
        glGenerateTextureMipmap(m_ID);
    }
}

void Texture2D::Clear(const void* clearValue) const {
    if (m_ID == 0) {
        return;
    }
    static constexpr std::array<float, 4> kZeroFloat{ 0.0f, 0.0f, 0.0f, 0.0f };
    const void* valuePtr = clearValue ? clearValue : static_cast<const void*>(kZeroFloat.data());
    glClearTexImage(m_ID, 0, m_DefaultUploadFormat, m_DefaultUploadType, valuePtr);
}

void Texture2D::Bind(uint32_t unit) const {
    glBindTextureUnit(unit, m_ID);
}

void Texture2D::Unbind(uint32_t unit) {
    glBindTextureUnit(unit, 0);
}

void Texture2D::BindImage(uint32_t unit, GLenum access, GLenum glFormat, int level) const {
    const GLenum fmt = (glFormat != 0) ? glFormat : m_InternalFormat;
    glBindImageTexture(unit, m_ID, level, GL_FALSE, 0, access, fmt);
}

} // namespace RealityTransformer
