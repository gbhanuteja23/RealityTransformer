#include "core/Input.h"

#include <GLFW/glfw3.h>

#include <array>
#include <cstddef>
#include <cstdlib>

namespace RealityTransformer {

namespace {

bool IsRunningInWSL() {
    return (std::getenv("WSL_DISTRO_NAME") != nullptr) || (std::getenv("WSL_INTEROP") != nullptr);
}

constexpr size_t kMaxKeys = 512;
constexpr size_t kMaxMouseButtons = 16;

struct InputState {
    GLFWwindow* window = nullptr;
    std::array<bool, kMaxKeys> keys{};
    std::array<bool, kMaxMouseButtons> mouseButtons{};
    glm::vec2 lastMousePos{ 0.0f, 0.0f };
    glm::vec2 mouseDelta{ 0.0f, 0.0f };
    glm::vec2 scrollDelta{ 0.0f, 0.0f };
    bool firstMouse = true;
    bool cursorCaptured = false;
    bool viewportFocused = true;
    bool viewportHovered = true;
};

InputState& GetInputState() {
    static InputState state;
    return state;
}

} // namespace

void Input::Init(GLFWwindow* window) {
    auto& state = GetInputState();
    state.window = window;
    state.keys.fill(false);
    state.mouseButtons.fill(false);
    state.lastMousePos = { 0.0f, 0.0f };
    state.mouseDelta = { 0.0f, 0.0f };
    state.scrollDelta = { 0.0f, 0.0f };
    state.firstMouse = true;
    state.cursorCaptured = false;
    state.viewportFocused = true;
    state.viewportHovered = true;

    if (window != nullptr) {
        double mx = 0.0;
        double my = 0.0;
        glfwGetCursorPos(window, &mx, &my);
        state.lastMousePos = { static_cast<float>(mx), static_cast<float>(my) };
    }
}

void Input::Shutdown() {
    auto& state = GetInputState();
    if (state.window != nullptr && state.cursorCaptured) {
        if (glfwRawMouseMotionSupported()) {
            glfwSetInputMode(state.window, GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
        }
        glfwSetInputMode(state.window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
    }
    state.window = nullptr;
    state.keys.fill(false);
    state.mouseButtons.fill(false);
    state.lastMousePos = { 0.0f, 0.0f };
    state.mouseDelta = { 0.0f, 0.0f };
    state.scrollDelta = { 0.0f, 0.0f };
    state.firstMouse = true;
    state.cursorCaptured = false;
    state.viewportFocused = true;
    state.viewportHovered = true;
}

void Input::OnWindowDestroyed(GLFWwindow* window) {
    if (window == nullptr) {
        return;
    }
    if (GetInputState().window == window) {
        Shutdown();
    }
}

void Input::BeginFrame() {
    auto& state = GetInputState();
    state.mouseDelta = { 0.0f, 0.0f };
    state.scrollDelta = { 0.0f, 0.0f };
}

bool Input::IsKeyDown(int key) {
    if (key < 0 || static_cast<size_t>(key) >= kMaxKeys) {
        return false;
    }
    return GetInputState().keys[static_cast<size_t>(key)];
}

bool Input::IsMouseButtonDown(int button) {
    if (button < 0 || static_cast<size_t>(button) >= kMaxMouseButtons) {
        return false;
    }
    return GetInputState().mouseButtons[static_cast<size_t>(button)];
}

glm::vec2 Input::GetMousePosition() {
    return GetInputState().lastMousePos;
}

glm::vec2 Input::GetMouseDelta() {
    return GetInputState().mouseDelta;
}

glm::vec2 Input::GetScrollDelta() {
    return GetInputState().scrollDelta;
}

void Input::SetCursorCaptured(bool captured) {
    auto& state = GetInputState();
    if (state.cursorCaptured == captured) {
        return;
    }
    state.cursorCaptured = captured;
    state.firstMouse = true;
    state.mouseDelta = { 0.0f, 0.0f };
    if (state.window != nullptr) {
        // WSLg XWayland/RDP does not properly warp the Windows host pointer on
        // GLFW_CURSOR_DISABLED and reports unscaled virtual coordinates on XI_RawMotion,
        // causing violent camera spins. Keep normal cursor mode in WSLg and compute
        // smooth 1:1 relative deltas directly in OnCursorPosEvent.
        if (IsRunningInWSL()) {
            double mx = 0.0;
            double my = 0.0;
            glfwGetCursorPos(state.window, &mx, &my);
            state.lastMousePos = { static_cast<float>(mx), static_cast<float>(my) };
            return;
        }

        if (captured) {
            glfwSetInputMode(state.window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
            if (glfwRawMouseMotionSupported()) {
                glfwSetInputMode(state.window, GLFW_RAW_MOUSE_MOTION, GLFW_TRUE);
            }
        } else {
            if (glfwRawMouseMotionSupported()) {
                glfwSetInputMode(state.window, GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
            }
            glfwSetInputMode(state.window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        }
    }
}

bool Input::IsCursorCaptured() {
    return GetInputState().cursorCaptured;
}

void Input::SetViewportFocused(bool focused) {
    GetInputState().viewportFocused = focused;
}

bool Input::IsViewportFocused() {
    return GetInputState().viewportFocused;
}

void Input::SetViewportHovered(bool hovered) {
    GetInputState().viewportHovered = hovered;
}

bool Input::IsViewportHovered() {
    return GetInputState().viewportHovered;
}

void Input::OnKeyEvent(int key, int action) {
    if (key < 0 || static_cast<size_t>(key) >= kMaxKeys) {
        return;
    }
    auto& state = GetInputState();
    if (action == GLFW_PRESS || action == GLFW_REPEAT) {
        state.keys[static_cast<size_t>(key)] = true;
    } else if (action == GLFW_RELEASE) {
        state.keys[static_cast<size_t>(key)] = false;
    }
}

void Input::OnMouseButtonEvent(int button, int action) {
    if (button < 0 || static_cast<size_t>(button) >= kMaxMouseButtons) {
        return;
    }
    auto& state = GetInputState();
    if (action == GLFW_PRESS) {
        state.mouseButtons[static_cast<size_t>(button)] = true;
    } else if (action == GLFW_RELEASE) {
        state.mouseButtons[static_cast<size_t>(button)] = false;
    }
}

void Input::OnCursorPosEvent(double x, double y) {
    auto& state = GetInputState();
    const glm::vec2 pos{ static_cast<float>(x), static_cast<float>(y) };
    if (state.firstMouse) {
        state.lastMousePos = pos;
        state.firstMouse = false;
        return;
    }
    state.mouseDelta += (pos - state.lastMousePos);
    state.lastMousePos = pos;
}

void Input::OnScrollEvent(double xOffset, double yOffset) {
    auto& state = GetInputState();
    state.scrollDelta.x += static_cast<float>(xOffset);
    state.scrollDelta.y += static_cast<float>(yOffset);
}

} // namespace RealityTransformer
