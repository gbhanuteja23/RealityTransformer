#pragma once

#include "rhi/Buffer.h"
#include "rhi/ComputeShader.h"
#include "rhi/Texture2D.h"

#include <cstdint>
#include <filesystem>
#include <optional>

namespace RealityTransformer {

struct DenoiserSettings {
    float phiColor = 0.65f;
    float phiNormal = 0.15f;
    float phiAlbedo = 0.20f;
};

class ATrousDenoiser {
public:
    ATrousDenoiser() = default;

    static std::optional<ATrousDenoiser> Create(
        uint32_t width,
        uint32_t height,
        const std::filesystem::path& shadersDir);

    void Resize(uint32_t width, uint32_t height);

    void Denoise(
        const Texture2D& inputColor,
        const Texture2D& albedoGBuffer,
        const Texture2D& normalGBuffer,
        const DenoiserSettings& settings = {});

    const Texture2D& GetOutputTexture() const noexcept { return m_PingTex; }
    uint32_t GetWidth() const noexcept { return m_Width; }
    uint32_t GetHeight() const noexcept { return m_Height; }
    bool IsValid() const noexcept {
        return m_Shader.IsValid() && m_PingTex.IsValid() && m_PongTex.IsValid() && m_ParamsUBO.IsValid();
    }

private:
    ComputeShader m_Shader;
    Texture2D m_PingTex;
    Texture2D m_PongTex;
    UBO m_ParamsUBO;
    uint32_t m_Width = 0;
    uint32_t m_Height = 0;
};

} // namespace RealityTransformer
