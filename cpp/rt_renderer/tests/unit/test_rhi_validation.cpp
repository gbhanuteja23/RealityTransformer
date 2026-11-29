#include "TestHarness.h"
#include "core/Window.h"
#include "rhi/Buffer.h"
#include "rhi/Framebuffer.h"
#include "rhi/GLCheck.h"
#include "rhi/Texture2D.h"

#include <glad/gl.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

using namespace RealityTransformer;

namespace {

WindowSpec MakeHiddenSpec(const char* title = "M1 RHI Validation Test") {
    WindowSpec spec;
    spec.title = title;
    spec.width = 160;
    spec.height = 120;
    spec.visible = false;
    spec.vsync = false;
    spec.debugContext = true;
    return spec;
}

} // namespace

RT_TEST_CASE(RHI_Texture2DValidationAndResizePreservation) {
    auto win = Window::Create(MakeHiddenSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    GLint maxTexSize = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTexSize);
    RT_EXPECT_TRUE(maxTexSize > 0);
    const uint32_t oversized = static_cast<uint32_t>(maxTexSize) + 1024u;

    auto badZero = Texture2D::Create(0, 4, TextureFormat::RGBA8);
    RT_EXPECT_FALSE(badZero.has_value());
    RT_EXPECT_EQ(static_cast<uint32_t>(glGetError()), static_cast<uint32_t>(GL_NO_ERROR));

    auto badWide = Texture2D::Create(oversized, 4, TextureFormat::RGBA8);
    RT_EXPECT_FALSE(badWide.has_value());
    RT_EXPECT_EQ(static_cast<uint32_t>(glGetError()), static_cast<uint32_t>(GL_NO_ERROR));

    auto badTall = Texture2D::Create(4, oversized, TextureFormat::RGBA8);
    RT_EXPECT_FALSE(badTall.has_value());
    RT_EXPECT_EQ(static_cast<uint32_t>(glGetError()), static_cast<uint32_t>(GL_NO_ERROR));

    auto tex = Texture2D::Create(4, 4, TextureFormat::RGBA8, TextureFilter::Nearest);
    RT_EXPECT_TRUE(tex.has_value());
    if (!tex) {
        return;
    }

    const GLuint originalID = tex->GetID();
    tex->Resize(0, 0);
    RT_EXPECT_TRUE(tex->IsValid());
    RT_EXPECT_EQ(tex->GetID(), originalID);
    RT_EXPECT_EQ(tex->GetWidth(), uint32_t{ 4 });
    RT_EXPECT_EQ(tex->GetHeight(), uint32_t{ 4 });

    tex->Resize(oversized, 4);
    RT_EXPECT_TRUE(tex->IsValid());
    RT_EXPECT_EQ(tex->GetID(), originalID);
    RT_EXPECT_EQ(tex->GetWidth(), uint32_t{ 4 });
    RT_EXPECT_EQ(tex->GetHeight(), uint32_t{ 4 });

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("RHI_Texture2DValidation", { 0u, 0u, true, true }));
}

RT_TEST_CASE(RHI_FramebufferEdgeCasesAndBindGuard) {
    auto win = Window::Create(MakeHiddenSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    // 1. 0x0 and 0x100 rejected cleanly
    FramebufferSpec zeroSpec;
    zeroSpec.width = 0;
    zeroSpec.height = 0;
    RT_EXPECT_FALSE(Framebuffer::Create(zeroSpec).has_value());
    RT_EXPECT_EQ(static_cast<uint32_t>(glGetError()), static_cast<uint32_t>(GL_NO_ERROR));

    zeroSpec.height = 100;
    RT_EXPECT_FALSE(Framebuffer::Create(zeroSpec).has_value());
    RT_EXPECT_EQ(static_cast<uint32_t>(glGetError()), static_cast<uint32_t>(GL_NO_ERROR));

    // 2. Exceeding GL_MAX_FRAMEBUFFER_WIDTH rejected cleanly
    GLint maxFbW = 0;
    glGetIntegerv(GL_MAX_FRAMEBUFFER_WIDTH, &maxFbW);
    RT_EXPECT_TRUE(maxFbW > 0);
    FramebufferSpec hugeSpec;
    hugeSpec.width = static_cast<uint32_t>(maxFbW) + 1024u;
    hugeSpec.height = 16;
    RT_EXPECT_FALSE(Framebuffer::Create(hugeSpec).has_value());
    RT_EXPECT_EQ(static_cast<uint32_t>(glGetError()), static_cast<uint32_t>(GL_NO_ERROR));

    // 3. Exceeding GL_MAX_COLOR_ATTACHMENTS rejected cleanly
    GLint maxColorAtt = 0;
    glGetIntegerv(GL_MAX_COLOR_ATTACHMENTS, &maxColorAtt);
    RT_EXPECT_TRUE(maxColorAtt > 0);
    FramebufferSpec tooManySpec;
    tooManySpec.width = 32;
    tooManySpec.height = 32;
    tooManySpec.colorAttachments.assign(
        static_cast<size_t>(maxColorAtt) + 1u,
        FramebufferAttachmentSpec{ TextureFormat::RGBA8, TextureFilter::Linear });
    RT_EXPECT_FALSE(Framebuffer::Create(tooManySpec).has_value());
    RT_EXPECT_EQ(static_cast<uint32_t>(glGetError()), static_cast<uint32_t>(GL_NO_ERROR));

    // 4. Depth-only framebuffer completeness
    FramebufferSpec depthSpec;
    depthSpec.width = 32;
    depthSpec.height = 32;
    depthSpec.colorAttachments.clear();
    depthSpec.hasDepthStencil = true;
    auto depthFbo = Framebuffer::Create(depthSpec);
    RT_EXPECT_TRUE(depthFbo.has_value());
    if (depthFbo) {
        RT_EXPECT_TRUE(depthFbo->IsComplete());
        RT_EXPECT_TRUE(depthFbo->GetDepthAttachment() != nullptr);
        RT_EXPECT_EQ(depthFbo->GetColorAttachmentID(0), GLuint{ 0 });
        depthFbo->Bind();
        glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        Framebuffer::Unbind();
    }

    // 5. Resize(0, 0) & oversized Resize preserve existing valid FBO; moved-from Bind() is a no-op
    FramebufferSpec validSpec;
    validSpec.width = 32;
    validSpec.height = 32;
    auto fbo = Framebuffer::Create(validSpec);
    RT_EXPECT_TRUE(fbo.has_value());
    if (fbo) {
        const GLuint origId = fbo->GetID();
        fbo->Resize(0, 0);
        RT_EXPECT_EQ(fbo->GetID(), origId);
        RT_EXPECT_EQ(fbo->GetWidth(), uint32_t{ 32 });
        RT_EXPECT_EQ(fbo->GetHeight(), uint32_t{ 32 });

        fbo->Resize(hugeSpec.width, 16);
        RT_EXPECT_EQ(fbo->GetID(), origId);
        RT_EXPECT_TRUE(fbo->IsComplete());

        Framebuffer movedFbo(std::move(*fbo));
        RT_EXPECT_FALSE(fbo->IsValid());
        movedFbo.Bind();
        fbo->Bind(); // Must NOT bind FBO 0 or overwrite viewport
        GLint drawFbo = 0;
        glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &drawFbo);
        RT_EXPECT_EQ(static_cast<GLuint>(drawFbo), movedFbo.GetID());
        std::array<GLint, 4> viewport{};
        glGetIntegerv(GL_VIEWPORT, viewport.data());
        RT_EXPECT_EQ(viewport[2], GLint{ 32 });
        RT_EXPECT_EQ(viewport[3], GLint{ 32 });
        Framebuffer::Unbind();
    }

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("RHI_FramebufferEdgeCases", { 0u, 0u, true, true }));
}

RT_TEST_CASE(RHI_BufferSSBOUploadAndOverflowGuards) {
    auto win = Window::Create(MakeHiddenSpec());
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    // 1. SSBO Upload: initial -> same-size -> grow -> shrink -> empty
    const std::array<uint32_t, 4> initData = { 10u, 20u, 30u, 40u };
    auto ssbo = SSBO::Create(initData.size() * sizeof(uint32_t), initData.data());
    RT_EXPECT_TRUE(ssbo.has_value());
    if (!ssbo) {
        return;
    }
    RT_EXPECT_EQ(ssbo->GetSizeBytes(), size_t{ 16 });

    const std::array<uint32_t, 4> sameSizeData = { 11u, 22u, 33u, 44u };
    ssbo->Upload<uint32_t>(sameSizeData);
    RT_EXPECT_EQ(ssbo->GetSizeBytes(), size_t{ 16 });
    std::vector<uint32_t> readBuf(4, 0u);
    RT_EXPECT_TRUE(ssbo->ReadBack(0, 16, readBuf.data()));
    RT_EXPECT_EQ(readBuf[0], uint32_t{ 11 });
    RT_EXPECT_EQ(readBuf[3], uint32_t{ 44 });

    const std::array<uint32_t, 8> growData = { 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u };
    ssbo->Upload<uint32_t>(growData);
    RT_EXPECT_EQ(ssbo->GetSizeBytes(), size_t{ 32 });
    readBuf.assign(8, 0u);
    RT_EXPECT_TRUE(ssbo->ReadBack(0, 32, readBuf.data()));
    RT_EXPECT_EQ(readBuf[0], uint32_t{ 1 });
    RT_EXPECT_EQ(readBuf[7], uint32_t{ 8 });

    // Non-zero offset UpdateSubData
    const std::array<uint32_t, 2> patch = { 99u, 100u };
    ssbo->UpdateSubData(2 * sizeof(uint32_t), std::as_bytes(std::span<const uint32_t>(patch)));
    RT_EXPECT_TRUE(ssbo->ReadBack(0, 32, readBuf.data()));
    RT_EXPECT_EQ(readBuf[1], uint32_t{ 2 });
    RT_EXPECT_EQ(readBuf[2], uint32_t{ 99 });
    RT_EXPECT_EQ(readBuf[3], uint32_t{ 100 });
    RT_EXPECT_EQ(readBuf[4], uint32_t{ 5 });

    // Shrink
    const std::array<uint32_t, 2> shrinkData = { 77u, 88u };
    ssbo->Upload<uint32_t>(shrinkData);
    RT_EXPECT_EQ(ssbo->GetSizeBytes(), size_t{ 8 });
    std::array<uint32_t, 2> shrinkRead{};
    RT_EXPECT_TRUE(ssbo->ReadBack(0, 8, shrinkRead.data()));
    RT_EXPECT_EQ(shrinkRead[0], uint32_t{ 77 });
    RT_EXPECT_EQ(shrinkRead[1], uint32_t{ 88 });

    // OOB & size_t addition overflow checks (Reviewer 2 Finding 2)
    constexpr size_t kOverflowOffset = std::numeric_limits<size_t>::max() - 2;
    ssbo->UpdateSubData(ssbo->GetSizeBytes(), std::as_bytes(std::span<const uint32_t>(patch)));
    ssbo->UpdateSubData(kOverflowOffset, std::as_bytes(std::span<const uint32_t>(patch)));
    ssbo->BindRange(0, kOverflowOffset, 8);
    RT_EXPECT_FALSE(ssbo->ReadBack(ssbo->GetSizeBytes() - 2, 4, shrinkRead.data()));
    RT_EXPECT_FALSE(ssbo->ReadBack(kOverflowOffset, 8, shrinkRead.data()));
    RT_EXPECT_TRUE(ssbo->ReadBack(0, 8, shrinkRead.data()));
    RT_EXPECT_EQ(shrinkRead[0], uint32_t{ 77 });
    RT_EXPECT_EQ(shrinkRead[1], uint32_t{ 88 });

    // Empty upload
    ssbo->Upload(std::span<const std::byte>{});
    RT_EXPECT_EQ(ssbo->GetSizeBytes(), size_t{ 0 });
    RT_EXPECT_FALSE(ssbo->ReadBack(0, 4, shrinkRead.data()));

    // Overflow checks on VertexBuffer and UniformBuffer
    auto vbo = VertexBuffer::CreateEmpty(16);
    auto ubo = UBO::Create(16);
    RT_EXPECT_TRUE(vbo.has_value() && ubo.has_value());
    if (vbo && ubo) {
        vbo->UpdateSubData(kOverflowOffset, std::as_bytes(std::span<const uint32_t>(patch)));
        ubo->UpdateSubData(kOverflowOffset, std::as_bytes(std::span<const uint32_t>(patch)));
    }

    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("RHI_BufferSSBOAndOverflow", { 0u, 0u, true, true }));
}
