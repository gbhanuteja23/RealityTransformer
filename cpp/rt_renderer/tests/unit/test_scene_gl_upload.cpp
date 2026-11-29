#include "TestHarness.h"
#include "core/Window.h"
#include "rhi/Framebuffer.h"
#include "rhi/GLCheck.h"
#include "rhi/Shader.h"
#include "scene/BuiltinScenes.h"
#include "scene/Mesh.h"
#include "scene/ModelLoader.h"
#include "scene/Scene.h"

#include <glad/gl.h>

#include <array>
#include <filesystem>

using namespace RealityTransformer;

RT_TEST_CASE(Mesh_GPUVertexArrayUploadAndDraw) {
    WindowSpec spec;
    spec.title = "M2 Scene GL Upload Test";
    spec.width = 256;
    spec.height = 256;
    spec.visible = false;
    spec.vsync = false;
    spec.debugContext = true;

    auto win = Window::Create(spec);
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("M2_Startup"));

    Mesh quad;
    quad.name = "FullscreenTestQuad";
    quad.vertices = {
        Vertex{ glm::vec3(-1.0f, -1.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f), glm::vec2(0.0f, 0.0f) },
        Vertex{ glm::vec3( 1.0f, -1.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f), glm::vec2(1.0f, 0.0f) },
        Vertex{ glm::vec3( 1.0f,  1.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f), glm::vec2(1.0f, 1.0f) },
        Vertex{ glm::vec3(-1.0f,  1.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f), glm::vec2(0.0f, 1.0f) }
    };
    quad.indices = { 0u, 1u, 2u, 0u, 2u, 3u };
    quad.ComputeBounds();

    RT_EXPECT_TRUE(quad.EnsureGPUUploaded());
    RT_EXPECT_TRUE(quad.IsUploaded());
    RT_EXPECT_TRUE(quad.GetVAO() != nullptr);

    static constexpr const char* kVert = R"(#version 460 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;
out vec3 vNormal;
out vec2 vUV;
void main() {
    vNormal = aNormal;
    vUV = aUV;
    gl_Position = vec4(aPos, 1.0);
}
)";
    static constexpr const char* kFrag = R"(#version 460 core
in vec3 vNormal;
in vec2 vUV;
out vec4 FragColor;
void main() {
    FragColor = vec4(vUV.x, vUV.y, vNormal.z, 1.0);
}
)";

    std::string err;
    auto shader = Shader::CreateFromSource(kVert, kFrag, "m2_quad.vert", "m2_quad.frag", {}, &err);
    RT_EXPECT_TRUE(shader.has_value());

    FramebufferSpec fbSpec;
    fbSpec.width = 64;
    fbSpec.height = 64;
    auto fbo = Framebuffer::Create(fbSpec);
    RT_EXPECT_TRUE(fbo.has_value() && fbo->IsComplete());

    if (shader && fbo) {
        fbo->Bind();
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        shader->Bind();
        quad.GetVAO()->Bind();
        glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(quad.GetIndexCount()), GL_UNSIGNED_INT, nullptr);
        VertexArray::Unbind();
        Shader::Unbind();

        std::array<uint8_t, 4> centerPixel{};
        glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, centerPixel.data());
        Framebuffer::Unbind();

        // At center (uv ~ 0.5, 0.5, normal.z == 1.0): expect ~ (128, 128, 255, 255)
        RT_EXPECT_TRUE(centerPixel[0] >= 110 && centerPixel[0] <= 145);
        RT_EXPECT_TRUE(centerPixel[1] >= 110 && centerPixel[1] <= 145);
        RT_EXPECT_TRUE(centerPixel[2] >= 250);
        RT_EXPECT_EQ(centerPixel[3], uint8_t{ 255 });
    }

    // Also test uploading Cornell Box & Hal Tejas GPU textures under GL context
    Scene cornell;
    RT_EXPECT_TRUE(BuiltinScenes::LoadCornellBox(cornell));
    for (auto& mesh : cornell.meshes) {
        RT_EXPECT_TRUE(mesh.UploadToGPU());
    }

    const std::filesystem::path halPath =
        std::filesystem::path(REALITY_SOURCE_DIR) /
        "legacy_samples/OpenGLProj6/models/hal_tejas/scene.gltf";
    if (std::filesystem::exists(halPath)) {
        Scene halScene;
        ModelLoadOptions halOpts;
        halOpts.loadGPUTextures = true;
        const auto halRes = ModelLoader::LoadGltf(halScene, halPath, halOpts);
        RT_EXPECT_TRUE(halRes.success);
        RT_EXPECT_EQ(halScene.textures.size(), size_t{ 3 });
        for (const auto& tex : halScene.textures) {
            RT_EXPECT_TRUE(tex.IsValid());
        }
        RT_EXPECT_TRUE(halScene.materials[0].albedoTextureIndex >= 0);
        RT_EXPECT_TRUE(halScene.materials[0].normalTextureIndex >= 0);
        RT_EXPECT_TRUE(halScene.materials[0].metallicRoughnessTextureIndex >= 0);
    }

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("M2_SceneGL_End", { 0u, 0u, true, true }));
}
