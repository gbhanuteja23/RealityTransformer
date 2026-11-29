#pragma once

#include <cstdint>
#include <functional>
#include <variant>

namespace RealityTransformer {

struct WindowCloseEvent {};

struct WindowResizeEvent {
    uint32_t width = 0;
    uint32_t height = 0;
};

struct KeyEvent {
    int key = 0;
    int scancode = 0;
    int action = 0;
    int mods = 0;
};

struct MouseButtonEvent {
    int button = 0;
    int action = 0;
    int mods = 0;
};

struct MouseMovedEvent {
    double x = 0.0;
    double y = 0.0;
    double dx = 0.0;
    double dy = 0.0;
};

struct MouseScrolledEvent {
    double xOffset = 0.0;
    double yOffset = 0.0;
};

using EventVariant = std::variant<
    WindowCloseEvent,
    WindowResizeEvent,
    KeyEvent,
    MouseButtonEvent,
    MouseMovedEvent,
    MouseScrolledEvent>;

using EventCallback = std::function<void(const EventVariant&)>;

} // namespace RealityTransformer
