#include "pathtracer/ATrousDenoiser.h"

#include "core/Logger.h"
#include "pathtracer/GPUStructs.h"

#include <algorithm>
#include <array>

namespace RealityTransformer {

std::optional<ATrousDenoiser> ATrousDenoiser::Create(
    uint32_t width,
    uint32_t height,
    const std::filesystem::path& shadersDir)
{
    if (width == 0u || height == 0u) {
        Logger::Error("ATrousDenoiser", "Cannot create ATrousDenoiser with zero dimensions.");
        return std::nullopt;
    }

    ShaderPreprocessOptions opts;
    opts.includeDirs = { shadersDir, shadersDir / "common" };

    std::string errLog;
    auto shader = ComputeShader::CreateFromFile(
        shadersDir / "pathtracer" / "atrous.comp",
        opts,
        &errLog);
    if (!shader || !shader->IsValid()) {
        Logger::Error("ATrousDenoiser", "Failed to compile atrous.comp:\n" + errLog);
        return std::nullopt;
    }

    auto ping = Texture2D::Create(width, height, TextureFormat::RGBA32F, TextureFilter::Nearest);
    auto pong = Texture2D::Create(width, height, TextureFormat::RGBA32F, TextureFilter::Nearest);
    auto ubo = UBO::Create(sizeof(DenoiserParamsUBO), nullptr, BufferUsage::Dynamic);

    if (!ping || !pong || !ubo) {
        Logger::Error("ATrousDenoiser", "Failed to allocate denoiser textures or UBO.");
        return std::nullopt;
    }

    ATrousDenoiser denoiser;
    denoiser.m_Shader = std::move(*shader);
    denoiser.m_PingTex = std::move(*ping);
    denoiser.m_PongTex = std::move(*pong);
    denoiser.m_ParamsUBO = std::move(*ubo);
    denoiser.m_Width = width;
    denoiser.m_Height = height;
    return denoiser;
}

void ATrousDenoiser::Resize(uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) {
        return;
    }
    if (width == m_Width && height == m_Height) {
        return;
    }

    m_PingTex.Resize(width, height);
    m_PongTex.Resize(width, height);
    m_Width = std::min(m_PingTex.GetWidth(), m_PongTex.GetWidth());
    m_Height = std::min(m_PingTex.GetHeight(), m_PongTex.GetHeight());
}

void ATrousDenoiser::Denoise(
    const Texture2D& inputColor,
    const Texture2D& albedoGBuffer,
    const Texture2D& normalGBuffer,
    const DenoiserSettings& settings)
{
    if (!IsValid() || m_Width == 0u || m_Height == 0u) {
        return;
    }

    const uint32_t groupsX = (m_Width + 7u) / 8u;
    const uint32_t groupsY = (m_Height + 7u) / 8u;

    albedoGBuffer.Bind(1);
    normalGBuffer.Bind(2);

    constexpr std::array<int, 3> kStepWidths = { 1, 2, 4 };
    for (int passIdx = 0; passIdx < 3; ++passIdx) {
        const Texture2D* srcTex = nullptr;
        const Texture2D* dstTex = nullptr;
        if (passIdx == 0) {
            srcTex = &inputColor;
            dstTex = &m_PingTex;
        } else if (passIdx == 1) {
            srcTex = &m_PingTex;
            dstTex = &m_PongTex;
        } else {
            srcTex = &m_PongTex;
            dstTex = &m_PingTex;
        }

        DenoiserParamsUBO params{};
        params.dims_step = glm::ivec4(
            static_cast<int>(m_Width),
            static_cast<int>(m_Height),
            kStepWidths[static_cast<size_t>(passIdx)],
            passIdx);
        params.phiParams = glm::vec4(
            settings.phiColor,
            settings.phiNormal,
            settings.phiAlbedo,
            0.0f);

        m_ParamsUBO.Upload(params);
        m_ParamsUBO.BindBase(2);

        srcTex->Bind(0);
        dstTex->BindImage(0, GL_WRITE_ONLY, GL_RGBA32F);

        m_Shader.Dispatch(
            groupsX,
            groupsY,
            1u,
            GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
    }

    glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    Texture2D::Unbind(0);
    Texture2D::Unbind(1);
    Texture2D::Unbind(2);
    ComputeShader::Unbind();
}

} // namespace RealityTransformer
