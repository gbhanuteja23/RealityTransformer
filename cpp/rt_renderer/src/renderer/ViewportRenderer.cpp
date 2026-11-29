#include "renderer/ViewportRenderer.h"

#include "core/Logger.h"

#include <algorithm>

namespace RealityTransformer {

std::optional<ViewportRenderer> ViewportRenderer::Create(
    uint32_t width,
    uint32_t height,
    const std::filesystem::path& shadersDir)
{
    const uint32_t safeW = std::max(width, 1u);
    const uint32_t safeH = std::max(height, 1u);

    auto pt = PathTracer::Create(safeW, safeH, shadersDir);
    auto raster = RasterPreviewPass::Create(safeW, safeH, shadersDir);
    auto display = DisplayPass::Create(safeW, safeH, shadersDir);

    if (!pt || !raster || !display) {
        Logger::Error("ViewportRenderer", "Failed to initialize sub-passes");
        return std::nullopt;
    }

    ViewportRenderer vr;
    vr.m_PathTracer = std::move(*pt);
    vr.m_RasterPass = std::move(*raster);
    vr.m_DisplayPass = std::move(*display);
    vr.m_Width = safeW;
    vr.m_Height = safeH;
    vr.m_ZeroSized = (width == 0u || height == 0u);
    return vr;
}

void ViewportRenderer::Resize(uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) {
        m_ZeroSized = true;
        return;
    }
    m_ZeroSized = false;
    if (width == m_Width && height == m_Height) {
        return;
    }
    m_PathTracer.Resize(width, height);
    m_RasterPass.Resize(width, height);
    m_DisplayPass.Resize(width, height);
    m_Width = width;
    m_Height = height;
}

void ViewportRenderer::ResetAccumulation() {
    m_PathTracer.ResetAccumulation();
}

void ViewportRenderer::Render(Scene& scene, RenderMode mode, const PathTracerSettings& settings) {
    if (!IsValid() || m_ZeroSized) {
        return;
    }

    // Clamp out-of-range RenderMode enum values safely to PathTraced
    const RenderMode safeMode =
        (static_cast<uint32_t>(mode) <= static_cast<uint32_t>(RenderMode::BVHHeatmap))
            ? mode
            : RenderMode::PathTraced;

    if (safeMode == RenderMode::RasterPBR) {
        m_RasterPass.Render(scene, m_Wireframe);
        m_DisplayPass.Render(m_RasterPass.GetOutputTexture(), DisplayMode::ToneMapped, m_Exposure);
        return;
    }

    // Detect switch to a different Scene instance (e.g. Cornell -> PBR Showcase)
    if (m_LastScenePtr != &scene) {
        scene.MarkGeometryDirty();
        scene.MarkMaterialsDirty();
        scene.MarkEnvironmentDirty();
        m_LastScenePtr = &scene;
    }

    m_PathTracer.SyncScene(scene);
    m_PathTracer.Render(scene.camera, settings);

    switch (safeMode) {
        case RenderMode::PathTraced:
            m_DisplayPass.Render(m_PathTracer.GetOutputTexture(), DisplayMode::ToneMapped, m_Exposure);
            break;
        case RenderMode::AlbedoBuffer:
            m_DisplayPass.Render(m_PathTracer.GetAlbedoGBuffer(), DisplayMode::Albedo, 1.0f);
            break;
        case RenderMode::NormalBuffer:
            m_DisplayPass.Render(m_PathTracer.GetNormalGBuffer(), DisplayMode::Normal, 1.0f);
            break;
        case RenderMode::BVHHeatmap:
            m_DisplayPass.Render(m_PathTracer.GetHeatmapTexture(), DisplayMode::BVHHeatmap, 1.0f);
            break;
        case RenderMode::RasterPBR:
        default:
            m_DisplayPass.Render(m_PathTracer.GetOutputTexture(), DisplayMode::ToneMapped, m_Exposure);
            break;
    }
}

uint32_t ViewportRenderer::GetDisplayTextureID() const noexcept {
    return m_DisplayPass.IsValid() ? m_DisplayPass.GetOutputTexture().GetID() : 0u;
}

const Texture2D& ViewportRenderer::GetDisplayTexture() const {
    return m_DisplayPass.GetOutputTexture();
}

PathTracerStats ViewportRenderer::GetPathTracerStats() const noexcept {
    PathTracerStats stats{};
    stats.accumulatedSamples = m_PathTracer.GetAccumulatedSamples();
    stats.totalTriangles = m_PathTracer.GetTotalTriangles();
    stats.bvhDepth = m_PathTracer.GetBVHDepth();
    stats.bvhRebuilds = m_PathTracer.GetBVHRebuildCount();
    return stats;
}

} // namespace RealityTransformer
