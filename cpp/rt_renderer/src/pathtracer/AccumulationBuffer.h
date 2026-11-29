#pragma once

#include "rhi/Texture2D.h"

#include <cstdint>
#include <optional>

namespace RealityTransformer {

class AccumulationBuffer {
public:
    AccumulationBuffer() = default;

    static std::optional<AccumulationBuffer> Create(uint32_t width, uint32_t height);

    void Resize(uint32_t width, uint32_t height);
    void Reset();
    void AdvanceSampleCount(uint32_t samples) noexcept { m_SampleCount += samples; }

    uint32_t GetSampleCount() const noexcept { return m_SampleCount; }
    uint32_t GetWidth() const noexcept { return m_Width; }
    uint32_t GetHeight() const noexcept { return m_Height; }

    const Texture2D& GetAccumulationTexture() const noexcept { return m_AccumTexture; }
    const Texture2D& GetAlbedoTexture() const noexcept { return m_AlbedoTexture; }
    const Texture2D& GetNormalTexture() const noexcept { return m_NormalTexture; }
    const Texture2D& GetHeatmapTexture() const noexcept { return m_HeatmapTexture; }

    bool IsValid() const noexcept {
        return m_AccumTexture.IsValid() &&
               m_AlbedoTexture.IsValid() &&
               m_NormalTexture.IsValid() &&
               m_HeatmapTexture.IsValid();
    }

private:
    Texture2D m_AccumTexture;
    Texture2D m_AlbedoTexture;
    Texture2D m_NormalTexture;
    Texture2D m_HeatmapTexture;
    uint32_t m_Width = 0;
    uint32_t m_Height = 0;
    uint32_t m_SampleCount = 0;
};

} // namespace RealityTransformer
