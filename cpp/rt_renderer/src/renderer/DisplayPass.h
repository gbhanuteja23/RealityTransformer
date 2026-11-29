#pragma once

#include "rhi/Framebuffer.h"
#include "rhi/Shader.h"
#include "rhi/Texture2D.h"
#include "rhi/VertexArray.h"

#include <cstdint>
#include <filesystem>
#include <optional>

namespace RealityTransformer {

enum class DisplayMode : uint32_t {
    ToneMapped = 0,
    RawLinear = 1,
    Albedo = 2,
    Normal = 3,
    BVHHeatmap = 4
};

class DisplayPass {
public:
    DisplayPass() = default;

    static std::optional<DisplayPass> Create(
        uint32_t width,
        uint32_t height,
        const std::filesystem::path& shadersDir);

    void Resize(uint32_t width, uint32_t height);
    void Render(const Texture2D& inputTex, DisplayMode mode = DisplayMode::ToneMapped, float exposure = 1.0f);

    const Texture2D& GetOutputTexture() const;
    uint32_t GetWidth() const noexcept { return m_Width; }
    uint32_t GetHeight() const noexcept { return m_Height; }

    bool IsValid() const noexcept {
        return m_Shader.IsValid() && m_Framebuffer.IsValid() && m_EmptyVAO.IsValid();
    }

private:
    Shader m_Shader;
    Framebuffer m_Framebuffer;
    std::optional<Framebuffer> m_RetiredFramebuffer;
    VertexArray m_EmptyVAO;

    uint32_t m_Width = 0;
    uint32_t m_Height = 0;
    bool m_ZeroSized = false;
};

} // namespace RealityTransformer
