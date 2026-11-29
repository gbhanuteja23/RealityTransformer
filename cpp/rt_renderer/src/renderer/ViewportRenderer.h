#pragma once

#include "pathtracer/PathTracer.h"
#include "renderer/DisplayPass.h"
#include "renderer/RasterPreviewPass.h"
#include "scene/Scene.h"

#include <cstdint>
#include <filesystem>
#include <optional>

namespace RealityTransformer {

enum class RenderMode : uint32_t {
    PathTraced = 0,
    RasterPBR = 1,
    AlbedoBuffer = 2,
    NormalBuffer = 3,
    BVHHeatmap = 4
};

struct PathTracerStats {
    uint32_t accumulatedSamples = 0;
    uint32_t totalTriangles = 0;
    uint32_t bvhDepth = 0;
    uint32_t bvhRebuilds = 0;
};

class ViewportRenderer {
public:
    ViewportRenderer() = default;

    static std::optional<ViewportRenderer> Create(
        uint32_t width,
        uint32_t height,
        const std::filesystem::path& shadersDir = PathTracer::ResolveDefaultShadersDir());

    void Resize(uint32_t width, uint32_t height);
    void ResetAccumulation();

    void Render(
        Scene& scene,
        RenderMode mode,
        const PathTracerSettings& settings = {});

    uint32_t GetDisplayTextureID() const noexcept;
    const Texture2D& GetDisplayTexture() const;
    PathTracerStats GetPathTracerStats() const noexcept;

    uint32_t GetWidth() const noexcept { return m_Width; }
    uint32_t GetHeight() const noexcept { return m_Height; }
    void SetWireframe(bool enabled) noexcept { m_Wireframe = enabled; }
    bool IsWireframe() const noexcept { return m_Wireframe; }
    void SetExposure(float exposure) noexcept { m_Exposure = exposure; }
    float GetExposure() const noexcept { return m_Exposure; }

    bool IsValid() const noexcept {
        return m_PathTracer.IsValid() && m_RasterPass.IsValid() && m_DisplayPass.IsValid();
    }

private:
    PathTracer m_PathTracer;
    RasterPreviewPass m_RasterPass;
    DisplayPass m_DisplayPass;

    const Scene* m_LastScenePtr = nullptr;
    uint32_t m_Width = 0;
    uint32_t m_Height = 0;
    bool m_ZeroSized = false;
    bool m_Wireframe = false;
    float m_Exposure = 1.0f;
};

} // namespace RealityTransformer
