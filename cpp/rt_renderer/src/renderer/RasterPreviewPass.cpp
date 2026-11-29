#include "renderer/RasterPreviewPass.h"

#include "core/Logger.h"

#include <glad/gl.h>
#include <glm/gtc/matrix_inverse.hpp>

#include <algorithm>
#include <cmath>

namespace RealityTransformer {

std::optional<RasterPreviewPass> RasterPreviewPass::Create(
    uint32_t width,
    uint32_t height,
    const std::filesystem::path& shadersDir)
{
    const uint32_t safeW = std::max(width, 1u);
    const uint32_t safeH = std::max(height, 1u);

    const std::filesystem::path rasterDir = shadersDir / "raster";
    std::string err;

    auto pbr = Shader::CreateFromFiles(rasterDir / "pbr_preview.vert", rasterDir / "pbr_preview.frag", {}, &err);
    if (!pbr || !pbr->IsValid()) {
        Logger::Error("RasterPreviewPass", "Failed to compile pbr_preview shader: " + err);
        return std::nullopt;
    }

    auto sky = Shader::CreateFromFiles(rasterDir / "sky_gradient.vert", rasterDir / "sky_gradient.frag", {}, &err);
    if (!sky || !sky->IsValid()) {
        Logger::Error("RasterPreviewPass", "Failed to compile sky_gradient shader: " + err);
        return std::nullopt;
    }

    auto wire = Shader::CreateFromFiles(rasterDir / "pbr_preview.vert", rasterDir / "wireframe.frag", {}, &err);
    if (!wire || !wire->IsValid()) {
        Logger::Error("RasterPreviewPass", "Failed to compile wireframe shader: " + err);
        return std::nullopt;
    }

    FramebufferSpec fbSpec;
    fbSpec.width = safeW;
    fbSpec.height = safeH;
    fbSpec.colorAttachments = { { TextureFormat::RGBA32F, TextureFilter::Linear } };
    fbSpec.hasDepthStencil = true;
    fbSpec.depthFormat = TextureFormat::Depth24Stencil8;

    auto fbo = Framebuffer::Create(fbSpec);
    auto camUBO = UBO::Create(sizeof(CameraUBO), nullptr);
    auto objUBO = UBO::Create(sizeof(RasterObjectUBO), nullptr);
    auto emptyVAO = VertexArray::Create();

    if (!fbo || !fbo->IsComplete() || !camUBO || !objUBO || !emptyVAO) {
        Logger::Error("RasterPreviewPass", "Failed to allocate GPU resources");
        return std::nullopt;
    }

    RasterPreviewPass pass;
    pass.m_PBRShader = std::move(*pbr);
    pass.m_SkyShader = std::move(*sky);
    pass.m_WireShader = std::move(*wire);
    pass.m_Framebuffer = std::move(*fbo);
    pass.m_CameraUBO = std::move(*camUBO);
    pass.m_ObjectUBO = std::move(*objUBO);
    pass.m_EmptyVAO = std::move(*emptyVAO);
    pass.m_Width = safeW;
    pass.m_Height = safeH;
    pass.m_ZeroSized = (width == 0u || height == 0u);
    return pass;
}

void RasterPreviewPass::Resize(uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) {
        m_ZeroSized = true;
        return;
    }
    m_ZeroSized = false;
    if (width == m_Width && height == m_Height) {
        return;
    }
    m_Framebuffer.Resize(width, height);
    m_Width = width;
    m_Height = height;
}

void RasterPreviewPass::Render(Scene& scene, bool wireframe) {
    if (!IsValid() || m_ZeroSized) {
        return;
    }

    scene.UpdateTransforms();

    CameraUBO camData{};
    camData.view = scene.camera.GetView();
    camData.projection = scene.camera.GetProjection();
    camData.invView = scene.camera.GetInvView();
    camData.invProjection = scene.camera.GetInvProjection();
    const glm::vec3 camPos = scene.camera.GetPosition();
    camData.position_fov = glm::vec4(camPos, glm::radians(scene.camera.GetFovDegrees()));
    camData.near_far_aspect_pad = glm::vec4(
        scene.camera.GetNearPlane(),
        scene.camera.GetFarPlane(),
        scene.camera.GetAspectRatio(),
        0.0f);
    m_CameraUBO.Upload(camData);

    // Find an emissive entity to serve as a scene-aware key light, else fallback upper-right studio light
    glm::vec3 keyLightPos(2.5f, 4.5f, 3.0f);
    glm::vec3 keyLightColor(1.0f, 0.98f, 0.94f);
    float keyLightInt = 5.0f;
    for (const auto& ent : scene.entities) {
        if (!ent.visible || ent.materialIndex < 0 ||
            static_cast<size_t>(ent.materialIndex) >= scene.materials.size()) {
            continue;
        }
        const Material& mat = scene.materials[static_cast<size_t>(ent.materialIndex)];
        if (mat.IsEmissive()) {
            glm::vec3 worldPos(ent.transform.GetWorldMatrix()[3]);
            if (ent.meshIndex >= 0 && static_cast<size_t>(ent.meshIndex) < scene.meshes.size()) {
                const glm::vec3 localCenter = scene.meshes[static_cast<size_t>(ent.meshIndex)].localBounds.Center();
                worldPos = glm::vec3(ent.transform.GetWorldMatrix() * glm::vec4(localCenter, 1.0f));
            }
            keyLightPos = worldPos;
            keyLightColor = mat.emissionColor;
            keyLightInt = std::clamp(mat.emissionStrength * 0.45f, 1.5f, 12.0f);
            break;
        }
    }

    const glm::vec4 skyZenithInt(scene.environment.skyZenithColor, scene.environment.intensity);
    const glm::vec4 skyHorizonType(
        scene.environment.skyHorizonColor,
        scene.environment.type == EnvironmentType::SolidColor ? 1.0f : 0.0f);
    const glm::vec4 groundColor(scene.environment.groundColor, 1.0f);

    m_Framebuffer.Bind();
    glViewport(0, 0, static_cast<GLsizei>(m_Width), static_cast<GLsizei>(m_Height));
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    m_CameraUBO.BindBase(0);

    // 1. Background sky/solid fullscreen pass
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    m_SkyShader.Bind();
    m_SkyShader.SetVec4("u_SkyZenithIntensity", skyZenithInt);
    m_SkyShader.SetVec4("u_SkyHorizonType", skyHorizonType);
    m_SkyShader.SetVec4("u_GroundColor", groundColor);
    m_EmptyVAO.Bind();
    glDrawArrays(GL_TRIANGLES, 0, 3);
    VertexArray::Unbind();
    Shader::Unbind();

    // 2. Geometry pass
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);

    if (wireframe) {
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
        m_WireShader.Bind();
        m_WireShader.SetVec4("u_WireColor", glm::vec4(0.25f, 0.92f, 0.88f, 1.0f));
    } else {
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        m_PBRShader.Bind();
        m_PBRShader.SetVec4("u_SkyZenithIntensity", skyZenithInt);
        m_PBRShader.SetVec4("u_SkyHorizonType", skyHorizonType);
        m_PBRShader.SetVec4("u_GroundColor", groundColor);
        m_PBRShader.SetVec4("u_KeyLightPosInt", glm::vec4(keyLightPos, keyLightInt));
        m_PBRShader.SetVec4("u_KeyLightColor", glm::vec4(keyLightColor, 1.0f));
        m_PBRShader.SetInt("u_AlbedoTex", 0);
    }

    m_ObjectUBO.BindBase(3);

    const Material defaultMat{};
    for (uint32_t entityIdx = 0; entityIdx < static_cast<uint32_t>(scene.entities.size()); ++entityIdx) {
        const Entity& ent = scene.entities[entityIdx];
        if (!ent.visible || ent.meshIndex < 0 || static_cast<size_t>(ent.meshIndex) >= scene.meshes.size()) {
            continue;
        }
        Mesh& mesh = scene.meshes[static_cast<size_t>(ent.meshIndex)];
        if (mesh.vertices.empty() || mesh.indices.empty()) {
            continue;
        }
        if (!mesh.EnsureGPUUploaded() || mesh.GetVAO() == nullptr) {
            continue;
        }

        const Material& mat = (ent.materialIndex >= 0 && static_cast<size_t>(ent.materialIndex) < scene.materials.size())
            ? scene.materials[static_cast<size_t>(ent.materialIndex)]
            : defaultMat;

        RasterObjectUBO objData{};
        objData.model = ent.transform.GetWorldMatrix();
        objData.normalMatrix = glm::mat4(ent.transform.GetNormalMatrix());
        objData.objectMeta = glm::uvec4(
            static_cast<uint32_t>(std::max(0, ent.materialIndex)),
            ent.id,
            mat.flags,
            0u);
        m_ObjectUBO.Upload(objData);

        if (!wireframe) {
            float hasAlbedoTex = 0.0f;
            if (mat.albedoTextureIndex >= 0 &&
                static_cast<size_t>(mat.albedoTextureIndex) < scene.textures.size() &&
                scene.textures[static_cast<size_t>(mat.albedoTextureIndex)].IsValid()) {
                scene.textures[static_cast<size_t>(mat.albedoTextureIndex)].Bind(0);
                hasAlbedoTex = 1.0f;
            }
            m_PBRShader.SetVec4("u_AlbedoRoughness", glm::vec4(mat.albedo, mat.roughness));
            m_PBRShader.SetVec4("u_EmissionStrength", glm::vec4(mat.emissionColor, mat.emissionStrength));
            m_PBRShader.SetVec4("u_PBRParams", glm::vec4(mat.metallic, mat.ior, mat.transmission, hasAlbedoTex));
        }

        mesh.GetVAO()->Bind();
        glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(mesh.GetIndexCount()), GL_UNSIGNED_INT, nullptr);
    }

    // Restore spotless GL state
    if (wireframe) {
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    }
    glBindTextureUnit(0, 0);
    VertexArray::Unbind();
    Shader::Unbind();
    Framebuffer::Unbind();
}

const Texture2D& RasterPreviewPass::GetOutputTexture() const {
    return m_Framebuffer.GetColorAttachment(0);
}

} // namespace RealityTransformer
