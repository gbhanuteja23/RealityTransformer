#include "TestHarness.h"
#include "core/Application.h"
#include "core/Input.h"
#include "core/Window.h"
#include "rhi/GLCheck.h"

#include <glad/gl.h>
#include <GLFW/glfw3.h>

#include <cstdint>
#include <utility>

using namespace RealityTransformer;

namespace {

WindowSpec MakeHiddenSpec(const char* title = "M1 Core Lifecycle Test") {
    WindowSpec spec;
    spec.title = title;
    spec.width = 240;
    spec.height = 180;
    spec.visible = false;
    spec.vsync = false;
    spec.debugContext = true;
    return spec;
}

class TestLifecycleApp final : public Application {
public:
    TestLifecycleApp(ApplicationConfig cfg, bool failInit)
        : Application(std::move(cfg))
        , m_FailInit(failInit)
    {
    }

    int initCalls = 0;
    int updateCalls = 0;
    int renderCalls = 0;
    int shutdownCalls = 0;

protected:
    bool OnInit() override {
        ++initCalls;
        return !m_FailInit;
    }
    void OnUpdate(float) override { ++updateCalls; }
    void OnRender() override { ++renderCalls; }
    void OnShutdown() override { ++shutdownCalls; }

private:
    bool m_FailInit = false;
};

} // namespace

RT_TEST_CASE(Core_WindowCursorCaptureTeardownSingleAndMultiWindow) {
    // 1. Single window destroyed while cursor capture is active (Reviewer 2 Finding 1 regression)
    {
        auto win = Window::Create(MakeHiddenSpec("CaptureSingle"));
        RT_EXPECT_TRUE(win.has_value());
        if (!win) {
            return;
        }
        Input::SetCursorCaptured(true);
        RT_EXPECT_TRUE(Input::IsCursorCaptured());

        // Jump guard: first cursor move after SetCursorCaptured(true) must yield zero delta
        Input::OnCursorPosEvent(250.0, 250.0);
        RT_EXPECT_EQ(Input::GetMouseDelta().x, 0.0f);
        RT_EXPECT_EQ(Input::GetMouseDelta().y, 0.0f);
    }
    RT_EXPECT_FALSE(Input::IsCursorCaptured());

    // 2. Multi-window: newest window (bound to Input) destroyed BEFORE older window while captured
    {
        auto w1 = Window::Create(MakeHiddenSpec("CaptureMulti1"));
        auto w2 = Window::Create(MakeHiddenSpec("CaptureMulti2"));
        RT_EXPECT_TRUE(w1.has_value() && w2.has_value());
        if (w1 && w2) {
            Input::SetCursorCaptured(true);
            RT_EXPECT_TRUE(Input::IsCursorCaptured());
            w2.reset(); // Must uncapture w2 before glfwDestroyWindow(w2)
            RT_EXPECT_FALSE(Input::IsCursorCaptured());
            glfwMakeContextCurrent(w1->GetNativeWindow());
            RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("MultiWindow_AfterW2Close", { 0u, 0u, true, true }));
        }
    }

    // 3. Multi-window: older window destroyed BEFORE newest window while newest is captured
    {
        auto w1 = Window::Create(MakeHiddenSpec("CaptureOrder1"));
        auto w2 = Window::Create(MakeHiddenSpec("CaptureOrder2"));
        RT_EXPECT_TRUE(w1.has_value() && w2.has_value());
        if (w1 && w2) {
            Input::SetCursorCaptured(true);
            w1.reset(); // Must NOT detach w2's Input binding
            RT_EXPECT_TRUE(Input::IsCursorCaptured());
            glfwMakeContextCurrent(w2->GetNativeWindow());
            w2->PollEvents();
        }
    }
    RT_EXPECT_FALSE(Input::IsCursorCaptured());
}

RT_TEST_CASE(Core_WindowRefCountingAndMoveSemantics) {
    // 1. Sequential create -> destroy (refcount 1 -> 0 -> glfwTerminate) -> recreate (glfwInit again)
    {
        auto seq1 = Window::Create(MakeHiddenSpec("Seq1"));
        RT_EXPECT_TRUE(seq1.has_value() && seq1->IsValid());
    }
    {
        auto seq2 = Window::Create(MakeHiddenSpec("Seq2"));
        RT_EXPECT_TRUE(seq2.has_value() && seq2->IsValid());
        if (seq2) {
            RT_EXPECT_TRUE(GLAD_GL_VERSION_4_6 != 0);
            RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("SequentialWindowRecreate", { 0u, 0u, true, true }));
        }
    }

    // 2. Move-construct and move-assign update glfwSetWindowUserPointer & preserve resize callbacks
    auto orig = Window::Create(MakeHiddenSpec("MoveSrc"));
    RT_EXPECT_TRUE(orig.has_value());
    if (!orig) {
        return;
    }

    Window movedCtor(std::move(*orig));
    RT_EXPECT_FALSE(orig->IsValid());
    RT_EXPECT_TRUE(orig->GetNativeWindow() == nullptr);
    RT_EXPECT_TRUE(movedCtor.IsValid());
    RT_EXPECT_EQ(glfwGetWindowUserPointer(movedCtor.GetNativeWindow()), static_cast<void*>(&movedCtor));

    auto other = Window::Create(MakeHiddenSpec("MoveTarget"));
    RT_EXPECT_TRUE(other.has_value());
    if (!other) {
        return;
    }

    *other = std::move(movedCtor);
    RT_EXPECT_FALSE(movedCtor.IsValid());
    RT_EXPECT_TRUE(movedCtor.GetNativeWindow() == nullptr);
    RT_EXPECT_TRUE(other->IsValid());
    RT_EXPECT_EQ(glfwGetWindowUserPointer(other->GetNativeWindow()), static_cast<void*>(&(*other)));

    uint32_t cbCount = 0;
    uint32_t cbWidth = 0;
    uint32_t cbHeight = 0;
    other->SetEventCallback([&](const EventVariant& ev) {
        if (const auto* resize = std::get_if<WindowResizeEvent>(&ev)) {
            ++cbCount;
            cbWidth = resize->width;
            cbHeight = resize->height;
        }
    });

    glfwSetWindowSize(other->GetNativeWindow(), 320, 200);
    other->PollEvents();
    if (cbCount > 0) {
        RT_EXPECT_EQ(cbWidth, other->GetWidth());
        RT_EXPECT_EQ(cbHeight, other->GetHeight());
    }
    glfwMakeContextCurrent(other->GetNativeWindow());
    RT_EXPECT_TRUE(GLCheck::VerifyCleanGLState("WindowMoveSemantics", { 0u, 0u, true, true }));
}

RT_TEST_CASE(Core_ApplicationMaxFramesAndOnInitFailure) {
    {
        ApplicationConfig cfg;
        cfg.window = MakeHiddenSpec("AppMaxFrames");
        cfg.maxFrames = 4;
        TestLifecycleApp app(cfg, false);
        const int exitCode = app.Run();
        RT_EXPECT_EQ(exitCode, 0);
        RT_EXPECT_EQ(app.initCalls, 1);
        RT_EXPECT_EQ(app.updateCalls, 4);
        RT_EXPECT_EQ(app.renderCalls, 4);
        RT_EXPECT_EQ(app.shutdownCalls, 1);
    }

    {
        ApplicationConfig cfg;
        cfg.window = MakeHiddenSpec("AppFailInit");
        cfg.maxFrames = 4;
        TestLifecycleApp failApp(cfg, true);
        const int exitCode = failApp.Run();
        RT_EXPECT_EQ(exitCode, 1);
        RT_EXPECT_EQ(failApp.initCalls, 1);
        RT_EXPECT_EQ(failApp.updateCalls, 0);
        RT_EXPECT_EQ(failApp.renderCalls, 0);
        RT_EXPECT_EQ(failApp.shutdownCalls, 0);
    }
}
