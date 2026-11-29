#include "TestHarness.h"
#include "core/Window.h"
#include "rhi/Buffer.h"
#include "rhi/ComputeShader.h"
#include "rhi/Framebuffer.h"
#include "rhi/GLCheck.h"
#include "rhi/Shader.h"
#include "rhi/Texture2D.h"
#include "rhi/VertexArray.h"

#include <glad/gl.h>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <utility>
#include <vector>

using namespace RealityTransformer;

namespace {

WindowSpec MakeHiddenSpec() {
    WindowSpec spec;
    spec.title = "M1 RHI DSA Roundtrip Test";
    spec.width = 256;
    spec.height = 256;
    spec.visible = false;
    spec.vsync = false;
    spec.debugContext = true;
    return spec;
}

} // namespace

RT_TEST_CASE(RHI_SSBOComputeAndTextureImageRoundtrip) {
    auto win = Window::Create(MakeHiddenSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    static constexpr const char* kCompSrc = R"(#version 460 core
layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) buffer DataBuf {
    uint values[];
};
layout(rgba32f, binding = 0) uniform writeonly image2D uImg;
void main() {
    uint idx = gl_GlobalInvocationID.x;
    values[idx] = values[idx] * 2u + 10u;
    imageStore(uImg, ivec2(int(idx), 0), vec4(float(idx + 1u), 0.25, 0.5, 1.0));
}
)";

    std::string errLog;
    auto cs = ComputeShader::CreateFromSource(kCompSrc, "roundtrip.comp", {}, &errLog);
    RT_EXPECT_TRUE(cs.has_value());
    if (!cs) {
        return;
    }

    std::vector<uint32_t> input = { 1u, 2u, 3u, 4u };
    auto ssbo = SSBO::Create(input.size() * sizeof(uint32_t), input.data());
    RT_EXPECT_TRUE(ssbo.has_value());

    auto tex = Texture2D::Create(4, 4, TextureFormat::RGBA32F, TextureFilter::Nearest);
    RT_EXPECT_TRUE(tex.has_value());
    if (!ssbo || !tex) {
        return;
    }

    ssbo->BindBase(0);
    tex->BindImage(0, GL_WRITE_ONLY);
    cs->Dispatch(1, 1, 1);
    ComputeShader::Unbind();

    std::vector<uint32_t> output(4, 0u);
    RT_EXPECT_TRUE(ssbo->ReadBack(0, output.size() * sizeof(uint32_t), output.data()));
    RT_EXPECT_EQ(output[0], uint32_t{ 12 });
    RT_EXPECT_EQ(output[1], uint32_t{ 14 });
    RT_EXPECT_EQ(output[2], uint32_t{ 16 });
    RT_EXPECT_EQ(output[3], uint32_t{ 18 });

    std::array<float, 4 * 4 * 4> pixels{};
    glGetTextureImage(tex->GetID(), 0, GL_RGBA, GL_FLOAT, static_cast<GLsizei>(pixels.size() * sizeof(float)), pixels.data());
    RT_EXPECT_EQ(pixels[0], 1.0f);
    RT_EXPECT_EQ(pixels[1], 0.25f);
    RT_EXPECT_EQ(pixels[4], 2.0f);

    tex->Resize(8, 8);
    RT_EXPECT_EQ(tex->GetWidth(), uint32_t{ 8 });
    RT_EXPECT_EQ(tex->GetHeight(), uint32_t{ 8 });

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("RHI_SSBOComputeAndTexture", { 0u, 0u, true, true }));
}

RT_TEST_CASE(RHI_Texture1ChannelGLRedRegression) {
    auto win = Window::Create(MakeHiddenSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    // Minimal valid 2x2 8-bit grayscale TGA (imageType=3, width=2, height=2, bpp=8)
    const std::filesystem::path tmpTga = std::filesystem::temp_directory_path() / "rt_test_gray_2x2.tga";
    {
        std::array<uint8_t, 22> tgaBytes = {
            0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            2, 0, 2, 0, 8, 0x20,
            10, 80, 160, 250
        };
        std::ofstream ofs(tmpTga, std::ios::out | std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(tgaBytes.data()), static_cast<std::streamsize>(tgaBytes.size()));
    }

    auto tex = Texture2D::LoadFromFile(tmpTga, false, false, TextureFilter::Nearest);
    std::error_code ec;
    std::filesystem::remove(tmpTga, ec);

    RT_EXPECT_TRUE(tex.has_value());
    if (!tex) {
        return;
    }

    RT_EXPECT_EQ(tex->GetWidth(), uint32_t{ 2 });
    RT_EXPECT_EQ(tex->GetHeight(), uint32_t{ 2 });
    RT_EXPECT_EQ(static_cast<uint32_t>(tex->GetGLInternalFormat()), static_cast<uint32_t>(GL_R8));

    GLint prevPack = 4;
    glGetIntegerv(GL_PACK_ALIGNMENT, &prevPack);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    std::array<uint8_t, 4> readPixels{};
    glGetTextureImage(tex->GetID(), 0, GL_RED, GL_UNSIGNED_BYTE, static_cast<GLsizei>(readPixels.size()), readPixels.data());
    glPixelStorei(GL_PACK_ALIGNMENT, prevPack);

    RT_EXPECT_EQ(static_cast<uint32_t>(readPixels[0]), uint32_t{ 10 });
    RT_EXPECT_EQ(static_cast<uint32_t>(readPixels[1]), uint32_t{ 80 });
    RT_EXPECT_EQ(static_cast<uint32_t>(readPixels[2]), uint32_t{ 160 });
    RT_EXPECT_EQ(static_cast<uint32_t>(readPixels[3]), uint32_t{ 250 });

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("RHI_Texture1ChannelGLRed", { 0u, 0u, true, true }));
}

RT_TEST_CASE(RHI_FramebufferVAOUBORenderRoundtrip) {
    auto win = Window::Create(MakeHiddenSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    static constexpr const char* kVertSrc = R"(#version 460 core
layout(location = 0) in vec3 aPos;
layout(std140, binding = 0) uniform ColorUBO {
    vec4 uColor;
};
out vec4 vColor;
void main() {
    vColor = uColor;
    gl_Position = vec4(aPos, 1.0);
}
)";

    static constexpr const char* kFragSrc = R"(#version 460 core
in vec4 vColor;
out vec4 FragColor;
void main() {
    FragColor = vColor;
}
)";

    auto shader = Shader::CreateFromSource(kVertSrc, kFragSrc);
    RT_EXPECT_TRUE(shader.has_value());

    const std::array<glm::vec3, 3> verts = {
        glm::vec3(-1.0f, -1.0f, 0.0f),
        glm::vec3( 3.0f, -1.0f, 0.0f),
        glm::vec3(-1.0f,  3.0f, 0.0f)
    };
    const std::array<uint32_t, 3> indices = { 0u, 1u, 2u };

    auto vbo = VertexBuffer::Create<glm::vec3>(verts);
    auto ebo = IndexBuffer::Create(indices);
    auto vao = VertexArray::Create();
    const glm::vec4 green(0.0f, 1.0f, 0.0f, 1.0f);
    auto ubo = UBO::Create(sizeof(glm::vec4), &green);

    FramebufferSpec fbSpec;
    fbSpec.width = 32;
    fbSpec.height = 32;
    auto fbo = Framebuffer::Create(fbSpec);

    RT_EXPECT_TRUE(shader && vbo && ebo && vao && ubo && fbo && fbo->IsComplete());
    if (!(shader && vbo && ebo && vao && ubo && fbo && fbo->IsComplete())) {
        return;
    }

    const std::array<VertexAttribute, 1> attrs = {
        VertexAttribute{ 0, 3, GL_FLOAT, false, 0 }
    };
    vao->AttachVertexBuffer(0, *vbo, sizeof(glm::vec3), attrs);
    vao->AttachIndexBuffer(*ebo);

    fbo->Resize(64, 64);
    RT_EXPECT_EQ(fbo->GetWidth(), uint32_t{ 64 });
    RT_EXPECT_EQ(fbo->GetHeight(), uint32_t{ 64 });
    RT_EXPECT_TRUE(fbo->IsComplete());

    fbo->Bind();
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    ubo->BindBase(0);
    shader->Bind();
    vao->Bind();
    glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_INT, nullptr);
    VertexArray::Unbind();
    Shader::Unbind();
    Framebuffer::Unbind();

    std::array<uint8_t, 4> centerPixel{};
    glGetTextureSubImage(
        fbo->GetColorAttachmentID(0),
        0,
        32, 32, 0,
        1, 1, 1,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        static_cast<GLsizei>(centerPixel.size()),
        centerPixel.data());

    RT_EXPECT_EQ(centerPixel[0], uint8_t{ 0 });
    RT_EXPECT_EQ(centerPixel[1], uint8_t{ 255 });
    RT_EXPECT_EQ(centerPixel[2], uint8_t{ 0 });
    RT_EXPECT_EQ(centerPixel[3], uint8_t{ 255 });

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("RHI_FramebufferVAOUBORender", { 0u, 0u, true, true }));
}

namespace {

struct alignas(16) MRTDrawParams {
    glm::vec4 color0;
    glm::vec4 color1;
    glm::vec4 offsetDepth; // .x=xOff, .y=yOff, .z=depthZ, .w=scale
};
static_assert(sizeof(MRTDrawParams) == 48);
static_assert(std::is_trivially_copyable_v<MRTDrawParams>);

template <typename U, typename Arg>
concept CanUBOUpload = requires(U& ubo, Arg&& arg) {
    ubo.Upload(std::forward<Arg>(arg));
};

template <typename Arg>
concept CanVBOCreate = requires(Arg&& arg) {
    VertexBuffer::Create(std::forward<Arg>(arg));
};

template <typename S, typename Arg>
concept CanSSBOUpload = requires(S& ssbo, Arg&& arg) {
    ssbo.Upload(std::forward<Arg>(arg));
};

// Compile-time overload resolution and safety checks for Buffer::Upload / Create
static_assert(CanUBOUpload<UniformBuffer, const MRTDrawParams&>);
static_assert(CanUBOUpload<UniformBuffer, std::span<const std::byte, sizeof(MRTDrawParams)>>);
static_assert(CanUBOUpload<UniformBuffer, std::span<std::byte>>);
static_assert(CanUBOUpload<UniformBuffer, std::span<const glm::vec4>>);
static_assert(!CanUBOUpload<UniformBuffer, const MRTDrawParams*>);
static_assert(!CanUBOUpload<UniformBuffer, const std::vector<int>&>);
static_assert(CanVBOCreate<std::span<const glm::vec3, 3>>);
static_assert(CanVBOCreate<std::span<glm::vec3>>);
static_assert(CanSSBOUpload<SSBO, std::span<const uint32_t, 4>>);

} // namespace

RT_TEST_CASE(RHI_FramebufferMRTAndUBOUploadRoundtrip) {
    auto win = Window::Create(MakeHiddenSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    static constexpr const char* kVertSrc = R"(#version 460 core
layout(location = 0) in vec2 aPos;
layout(std140, binding = 0) uniform DrawParams {
    vec4 uColor0;
    vec4 uColor1;
    vec4 uOffsetDepth;
};
out vec4 vColor0;
out vec4 vColor1;
void main() {
    vColor0 = uColor0;
    vColor1 = uColor1;
    vec2 pos = aPos * uOffsetDepth.w + uOffsetDepth.xy;
    gl_Position = vec4(pos, uOffsetDepth.z, 1.0);
}
)";

    static constexpr const char* kFragSrc = R"(#version 460 core
layout(std140, binding = 0) uniform DrawParams {
    vec4 uColor0;
    vec4 uColor1;
    vec4 uOffsetDepth;
};
in vec4 vColor0;
in vec4 vColor1;
layout(location = 0) out vec4 OutHDR0;
layout(location = 1) out vec4 OutHDR1;
void main() {
    OutHDR0 = (vColor0 + uColor0) * 0.5;
    OutHDR1 = (vColor1 + uColor1) * 0.5;
}
)";

    auto shader = Shader::CreateFromSource(kVertSrc, kFragSrc);
    RT_EXPECT_TRUE(shader.has_value());

    const std::array<glm::vec2, 4> quadVerts = {
        glm::vec2(-1.0f, -1.0f),
        glm::vec2( 1.0f, -1.0f),
        glm::vec2( 1.0f,  1.0f),
        glm::vec2(-1.0f,  1.0f)
    };
    const std::array<uint32_t, 6> quadIndices = { 0u, 1u, 2u, 0u, 2u, 3u };

    auto vbo = VertexBuffer::Create(std::span<const glm::vec2, 4>(quadVerts));
    auto ebo = IndexBuffer::Create(quadIndices);
    auto vao = VertexArray::Create();
    auto ubo = UBO::Create(sizeof(MRTDrawParams));

    FramebufferSpec fbSpec;
    fbSpec.width = 48;
    fbSpec.height = 32;
    fbSpec.colorAttachments = {
        FramebufferAttachmentSpec{ TextureFormat::RGBA16F, TextureFilter::Nearest },
        FramebufferAttachmentSpec{ TextureFormat::RGBA32F, TextureFilter::Nearest }
    };
    fbSpec.hasDepthStencil = true;
    fbSpec.depthFormat = TextureFormat::Depth24Stencil8;
    auto fbo = Framebuffer::Create(fbSpec);

    RT_EXPECT_TRUE(shader && vbo && ebo && vao && ubo && fbo && fbo->IsComplete());
    if (!(shader && vbo && ebo && vao && ubo && fbo && fbo->IsComplete())) {
        return;
    }

    const std::array<VertexAttribute, 1> attrs = {
        VertexAttribute{ 0, 2, GL_FLOAT, false, 0 }
    };
    vao->AttachVertexBuffer(0, *vbo, sizeof(glm::vec2), attrs);
    vao->AttachIndexBuffer(*ebo);

    fbo->Bind();
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClearDepth(1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    const MRTDrawParams nearPass{
        glm::vec4(2.5f, 0.5f, 0.1f, 1.0f),
        glm::vec4(10.0f, 20.0f, 30.0f, 1.0f),
        glm::vec4(0.0f, 0.0f, 0.0f, 1.0f)
    };
    // Exact call pattern that previously triggered infinite recursion SIGSEGV
    ubo->Upload(nearPass);
    ubo->BindBase(0);
    shader->Bind();
    vao->Bind();
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, nullptr);

    // Draw a far quad via static-extent std::as_bytes span + UpdateSubData; must be depth-rejected
    MRTDrawParams farPass{
        glm::vec4(99.0f, 99.0f, 99.0f, 1.0f),
        glm::vec4(99.0f, 99.0f, 99.0f, 1.0f),
        glm::vec4(0.0f, 0.0f, 0.5f, 1.0f)
    };
    ubo->Upload(std::as_bytes(std::span<const MRTDrawParams, 1>(&farPass, 1)));
    const glm::vec4 updatedDepth(0.0f, 0.0f, 0.8f, 1.0f);
    ubo->UpdateSubData(
        offsetof(MRTDrawParams, offsetDepth),
        std::as_bytes(std::span<const glm::vec4, 1>(&updatedDepth, 1)));
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, nullptr);

    glDisable(GL_DEPTH_TEST);
    VertexArray::Unbind();
    Shader::Unbind();
    Framebuffer::Unbind();

    std::array<float, 4> hdr0Pixel{};
    glGetTextureSubImage(
        fbo->GetColorAttachmentID(0),
        0,
        24, 16, 0,
        1, 1, 1,
        GL_RGBA,
        GL_FLOAT,
        static_cast<GLsizei>(hdr0Pixel.size() * sizeof(float)),
        hdr0Pixel.data());

    RT_EXPECT_TRUE(std::fabs(hdr0Pixel[0] - 2.5f) < 0.01f);
    RT_EXPECT_TRUE(std::fabs(hdr0Pixel[1] - 0.5f) < 0.01f);
    RT_EXPECT_TRUE(std::fabs(hdr0Pixel[2] - 0.1f) < 0.002f);
    RT_EXPECT_TRUE(std::fabs(hdr0Pixel[3] - 1.0f) < 0.01f);

    std::array<float, 4> hdr1Pixel{};
    glGetTextureSubImage(
        fbo->GetColorAttachmentID(1),
        0,
        24, 16, 0,
        1, 1, 1,
        GL_RGBA,
        GL_FLOAT,
        static_cast<GLsizei>(hdr1Pixel.size() * sizeof(float)),
        hdr1Pixel.data());

    RT_EXPECT_EQ(hdr1Pixel[0], 10.0f);
    RT_EXPECT_EQ(hdr1Pixel[1], 20.0f);
    RT_EXPECT_EQ(hdr1Pixel[2], 30.0f);
    RT_EXPECT_EQ(hdr1Pixel[3], 1.0f);

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("RHI_FramebufferMRTAndUBOUploadRoundtrip", { 0u, 0u, true, true }));
}
