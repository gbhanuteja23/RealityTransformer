#include "pathtracer/AccumulationBuffer.h"

#include "core/Logger.h"

#include <algorithm>

namespace RealityTransformer {

std::optional<AccumulationBuffer> AccumulationBuffer::Create(uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) {
        Logger::Error("AccumulationBuffer", "Cannot create AccumulationBuffer with zero dimensions.");
        return std::nullopt;
    }

    auto accum = Texture2D::Create(width, height, TextureFormat::RGBA32F, TextureFilter::Nearest);
    auto albedo = Texture2D::Create(width, height, TextureFormat::RGBA16F, TextureFilter::Nearest);
    auto normal = Texture2D::Create(width, height, TextureFormat::RGBA16F, TextureFilter::Nearest);
    auto heatmap = Texture2D::Create(width, height, TextureFormat::R32F, TextureFilter::Nearest);

    if (!accum || !albedo || !normal || !heatmap) {
        Logger::Error("AccumulationBuffer", "Failed to allocate one or more GPU accumulation/G-buffer textures.");
        return std::nullopt;
    }

    AccumulationBuffer buf;
    buf.m_AccumTexture = std::move(*accum);
    buf.m_AlbedoTexture = std::move(*albedo);
    buf.m_NormalTexture = std::move(*normal);
    buf.m_HeatmapTexture = std::move(*heatmap);
    buf.m_Width = width;
    buf.m_Height = height;
    buf.Reset();
    return buf;
}

void AccumulationBuffer::Resize(uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) {
        return;
    }
    if (width == m_Width && height == m_Height) {
        return;
    }

    m_AccumTexture.Resize(width, height);
    m_AlbedoTexture.Resize(width, height);
    m_NormalTexture.Resize(width, height);
    m_HeatmapTexture.Resize(width, height);
    m_Width = std::min({
        m_AccumTexture.GetWidth(),
        m_AlbedoTexture.GetWidth(),
        m_NormalTexture.GetWidth(),
        m_HeatmapTexture.GetWidth() });
    m_Height = std::min({
        m_AccumTexture.GetHeight(),
        m_AlbedoTexture.GetHeight(),
        m_NormalTexture.GetHeight(),
        m_HeatmapTexture.GetHeight() });
    Reset();
}

void AccumulationBuffer::Reset() {
    if (m_AccumTexture.IsValid()) {
        m_AccumTexture.Clear();
    }
    if (m_AlbedoTexture.IsValid()) {
        m_AlbedoTexture.Clear();
    }
    if (m_NormalTexture.IsValid()) {
        m_NormalTexture.Clear();
    }
    if (m_HeatmapTexture.IsValid()) {
        m_HeatmapTexture.Clear();
    }
    m_SampleCount = 0u;
}

} // namespace RealityTransformer
