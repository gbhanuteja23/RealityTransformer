#include "TestHarness.h"
#include "core/Events.h"
#include "core/Input.h"
#include "core/Timer.h"

#include <GLFW/glfw3.h>

#include <chrono>
#include <thread>
#include <variant>

using namespace RealityTransformer;

RT_TEST_CASE(Timer_MonotonicAndDeltaClamping) {
    Timer timer;
    RT_EXPECT_EQ(timer.GetFrameCount(), uint64_t{ 0 });

    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const float dt1 = timer.Tick(0.005f);
    RT_EXPECT_TRUE(dt1 <= 0.005f + 1e-6f);
    RT_EXPECT_TRUE(timer.GetRawDeltaSeconds() >= dt1);
    RT_EXPECT_EQ(timer.GetFrameCount(), uint64_t{ 1 });
    RT_EXPECT_TRUE(timer.GetElapsedSeconds() > 0.0);
    RT_EXPECT_TRUE(timer.GetElapsedMilliseconds() > 0.0);

    timer.Reset();
    RT_EXPECT_EQ(timer.GetFrameCount(), uint64_t{ 0 });
}

RT_TEST_CASE(Events_VariantDispatch) {
    EventVariant ev = WindowResizeEvent{ 1920u, 1080u };
    RT_EXPECT_TRUE(std::holds_alternative<WindowResizeEvent>(ev));
    const auto* resize = std::get_if<WindowResizeEvent>(&ev);
    RT_EXPECT_TRUE(resize != nullptr);
    if (resize) {
        RT_EXPECT_EQ(resize->width, uint32_t{ 1920 });
        RT_EXPECT_EQ(resize->height, uint32_t{ 1080 });
    }

    ev = MouseScrolledEvent{ 0.0, 2.5 };
    RT_EXPECT_TRUE(std::holds_alternative<MouseScrolledEvent>(ev));
}

RT_TEST_CASE(Input_SyntheticDeltasAndStateGating) {
    Input::Init(nullptr);
    Input::BeginFrame();

    // Out-of-bounds keys/buttons must never crash and always return false
    RT_EXPECT_FALSE(Input::IsKeyDown(-1));
    RT_EXPECT_FALSE(Input::IsKeyDown(9999));
    RT_EXPECT_FALSE(Input::IsMouseButtonDown(-1));
    RT_EXPECT_FALSE(Input::IsMouseButtonDown(99));

    Input::OnKeyEvent(GLFW_KEY_W, GLFW_PRESS);
    RT_EXPECT_TRUE(Input::IsKeyDown(GLFW_KEY_W));
    Input::OnKeyEvent(GLFW_KEY_W, GLFW_RELEASE);
    RT_EXPECT_FALSE(Input::IsKeyDown(GLFW_KEY_W));

    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_PRESS);
    RT_EXPECT_TRUE(Input::IsMouseButtonDown(GLFW_MOUSE_BUTTON_RIGHT));
    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_RELEASE);
    RT_EXPECT_FALSE(Input::IsMouseButtonDown(GLFW_MOUSE_BUTTON_RIGHT));

    // First cursor move must NOT spike mouseDelta
    Input::OnCursorPosEvent(100.0, 200.0);
    RT_EXPECT_EQ(Input::GetMouseDelta().x, 0.0f);
    RT_EXPECT_EQ(Input::GetMouseDelta().y, 0.0f);

    // Subsequent cursor moves accumulate delta until BeginFrame()
    Input::OnCursorPosEvent(115.0, 190.0);
    Input::OnCursorPosEvent(120.0, 195.0);
    RT_EXPECT_EQ(Input::GetMouseDelta().x, 20.0f);
    RT_EXPECT_EQ(Input::GetMouseDelta().y, -5.0f);

    Input::OnScrollEvent(1.0, -3.0);
    RT_EXPECT_EQ(Input::GetScrollDelta().x, 1.0f);
    RT_EXPECT_EQ(Input::GetScrollDelta().y, -3.0f);

    Input::BeginFrame();
    RT_EXPECT_EQ(Input::GetMouseDelta().x, 0.0f);
    RT_EXPECT_EQ(Input::GetMouseDelta().y, 0.0f);
    RT_EXPECT_EQ(Input::GetScrollDelta().x, 0.0f);
    RT_EXPECT_EQ(Input::GetScrollDelta().y, 0.0f);

    Input::SetViewportFocused(false);
    Input::SetViewportHovered(false);
    RT_EXPECT_FALSE(Input::IsViewportFocused());
    RT_EXPECT_FALSE(Input::IsViewportHovered());

    Input::Shutdown();
}
