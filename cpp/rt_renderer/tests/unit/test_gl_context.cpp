#include "TestHarness.h"
#include "core/Window.h"
#include "rhi/Framebuffer.h"
#include "rhi/GLCheck.h"

#include <glad/gl.h>

using namespace RealityTransformer;

RT_TEST_CASE(GLContext_CreatesOpenGL46CoreAndVerifiesCleanState) {
    WindowSpec spec;
    spec.title = "M1 GL Context Test";
    spec.width = 320;
    spec.height = 240;
    spec.visible = false;
    spec.vsync = false;
    spec.debugContext = true;

    auto win = Window::Create(spec);
    RT_EXPECT_TRUE(win.has_value());
    if (!win) {
        return;
    }

    RT_EXPECT_TRUE(win->IsValid());
    RT_EXPECT_TRUE(GLAD_GL_VERSION_4_6 != 0);
    RT_EXPECT_EQ(win->GetWidth(), uint32_t{ 320 });
    RT_EXPECT_EQ(win->GetHeight(), uint32_t{ 240 });

    const GLStateExpectation clean{ 0u, 0u, true, true };
    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("ContextStartup", clean));

    // Verify VerifyCleanGLState detects a non-zero FBO leak
    FramebufferSpec fbSpec;
    fbSpec.width = 64;
    fbSpec.height = 64;
    auto fbo = Framebuffer::Create(fbSpec);
    RT_EXPECT_TRUE(fbo.has_value());
    if (fbo) {
        fbo->Bind();
        RT_EXPECT_FALSE(GLCheck::VerifyCleanGLState("ExpectedFBOLeak", { 0u, 0u, true, false }));
        Framebuffer::Unbind();
        RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("AfterUnbind", clean));
    }

    // Verify VerifyCleanGLState detects and clears glGetError
    glEnable(0xDEADBEEFu); // intentional GL_INVALID_ENUM
    RT_EXPECT_FALSE(GLCheck::VerifyCleanGLState("ExpectedGLError", clean));
    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("AfterDrain", clean));
}
