#pragma once

#include "pathtracer/GPUStructs.h"
#include "rhi/Buffer.h"
#include "rhi/Framebuffer.h"
#include "rhi/Shader.h"
#include "rhi/Texture2D.h"
#include "rhi/VertexArray.h"
#include "scene/Scene.h"

#include <cstdint>
#include <filesystem>
#include <optional>

namespace RealityTransformer {

class RasterPreviewPass {
public:
    RasterPreviewPass() = default;

    static std::optional<RasterPreviewPass> Create(
        uint32_t width,
        uint32_t height,
        const std::filesystem::path& shadersDir);

    void Resize(uint32_t width, uint32_t height);
    void Render(Scene& scene, bool wireframe = false);

    const Texture2D& GetOutputTexture() const;
    uint32_t GetWidth() const noexcept { return m_Width; }
    uint32_t GetHeight() const noexcept { return m_Height; }

    bool IsValid() const noexcept {
        return m_PBRShader.IsValid() &&
               m_SkyShader.IsValid() &&
               m_WireShader.IsValid() &&
               m_Framebuffer.IsValid() &&
               m_CameraUBO.IsValid() &&
               m_ObjectUBO.IsValid() &&
               m_EmptyVAO.IsValid();
    }

private:
    Shader m_PBRShader;
    Shader m_SkyShader;
    Shader m_WireShader;
    Framebuffer m_Framebuffer;
    UBO m_CameraUBO;
    UBO m_ObjectUBO;
    VertexArray m_EmptyVAO;

    uint32_t m_Width = 0;
    uint32_t m_Height = 0;
    bool m_ZeroSized = false;
};

} // namespace RealityTransformer
