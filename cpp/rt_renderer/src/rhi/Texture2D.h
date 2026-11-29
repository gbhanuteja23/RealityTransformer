#pragma once

#include <glad/gl.h>

#include <cstdint>
#include <filesystem>
#include <optional>

namespace RealityTransformer {

enum class TextureFormat {
    RGBA8,
    RGBA16F,
    RGBA32F,
    R32F,
    SRGB8_ALPHA8,
    R8,
    RGB8,
    Depth24Stencil8
};

enum class TextureFilter {
    Nearest,
    Linear,
    LinearMipmapLinear
};

enum class TextureWrap {
    Repeat,
    ClampToEdge,
    ClampToBorder
};

struct TextureSpec {
    uint32_t width = 1;
    uint32_t height = 1;
    TextureFormat format = TextureFormat::RGBA8;
    TextureFilter minFilter = TextureFilter::Linear;
    TextureFilter magFilter = TextureFilter::Linear;
    TextureWrap wrap = TextureWrap::ClampToEdge;
    bool generateMipmaps = false;
};

class Texture2D {
public:
    Texture2D() = default;
    ~Texture2D();

    Texture2D(const Texture2D&) = delete;
    Texture2D& operator=(const Texture2D&) = delete;
    Texture2D(Texture2D&& other) noexcept;
    Texture2D& operator=(Texture2D&& other) noexcept;

    static std::optional<Texture2D> Create(const TextureSpec& spec, const void* initialData = nullptr);
    static std::optional<Texture2D> Create(
        uint32_t width,
        uint32_t height,
        TextureFormat format,
        TextureFilter filter = TextureFilter::Linear);

    static std::optional<Texture2D> LoadFromFile(
        const std::filesystem::path& path,
        bool srgb = true,
        bool flipVertically = true,
        TextureFilter filter = TextureFilter::LinearMipmapLinear);

    void Resize(uint32_t width, uint32_t height);
    void SetData(const void* data, GLenum uploadFormat = 0, GLenum uploadType = 0);
    void Clear(const void* clearValue = nullptr) const;

    void Bind(uint32_t unit = 0) const;
    static void Unbind(uint32_t unit = 0);
    void BindImage(uint32_t unit, GLenum access, GLenum glFormat = 0, int level = 0) const;

    GLuint GetID() const noexcept { return m_ID; }
    uint32_t GetWidth() const noexcept { return m_Spec.width; }
    uint32_t GetHeight() const noexcept { return m_Spec.height; }
    TextureFormat GetFormat() const noexcept { return m_Spec.format; }
    GLenum GetGLInternalFormat() const noexcept { return m_InternalFormat; }
    bool IsValid() const noexcept { return m_ID != 0; }
    explicit operator bool() const noexcept { return IsValid(); }

private:
    bool AllocateStorage();
    void Release();

    GLuint m_ID = 0;
    TextureSpec m_Spec{};
    GLenum m_InternalFormat = GL_RGBA8;
    GLenum m_DefaultUploadFormat = GL_RGBA;
    GLenum m_DefaultUploadType = GL_UNSIGNED_BYTE;
    GLsizei m_MipLevels = 1;
};

} // namespace RealityTransformer
