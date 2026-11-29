#pragma once

#include <glm/vec2.hpp>

struct GLFWwindow;

namespace RealityTransformer {

class Input {
public:
    static void Init(GLFWwindow* window);
    static void Shutdown();
    static void OnWindowDestroyed(GLFWwindow* window);

    // Call once per frame BEFORE Window::PollEvents() to zero per-frame deltas
    static void BeginFrame();

    static bool IsKeyDown(int key);
    static bool IsMouseButtonDown(int button);
    static glm::vec2 GetMousePosition();
    static glm::vec2 GetMouseDelta();
    static glm::vec2 GetScrollDelta();

    static void SetCursorCaptured(bool captured);
    static bool IsCursorCaptured();

    static void SetViewportFocused(bool focused);
    static bool IsViewportFocused();
    static void SetViewportHovered(bool hovered);
    static bool IsViewportHovered();

    // Callback / synthetic-test injection entrypoints
    static void OnKeyEvent(int key, int action);
    static void OnMouseButtonEvent(int button, int action);
    static void OnCursorPosEvent(double x, double y);
    static void OnScrollEvent(double xOffset, double yOffset);
};

} // namespace RealityTransformer
