#pragma once

#include "core/Events.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

struct GLFWwindow;

namespace RealityTransformer {

struct WindowSpec {
    std::string title = "RealityTransformer";
    uint32_t width = 1280;
    uint32_t height = 720;
    bool vsync = true;
    bool visible = true;        // false for headless/CI/CTest offscreen contexts
    bool maximized = false;     // true for interactive Studio default maximized launch
    bool debugContext = true;   // enables GLFW_OPENGL_DEBUG_CONTEXT + KHR_debug
    int glMajor = 4;
    int glMinor = 6;
};

class Window {
public:
    Window() = default;
    ~Window();

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;
    Window(Window&& other) noexcept;
    Window& operator=(Window&& other) noexcept;

    static std::optional<Window> Create(const WindowSpec& spec = {});

    GLFWwindow* GetNativeWindow() const noexcept { return m_Window; }
    uint32_t GetWidth() const noexcept { return m_Width; }
    uint32_t GetHeight() const noexcept { return m_Height; }
    float GetAspectRatio() const noexcept;

    void SetVSync(bool enabled);
    bool IsVSync() const noexcept { return m_VSync; }
    void SetTitle(std::string_view title);

    void PollEvents();
    void SwapBuffers();
    bool ShouldClose() const;
    void SetShouldClose(bool value);

    void SetEventCallback(EventCallback callback);
    bool IsValid() const noexcept { return m_Window != nullptr; }
    explicit operator bool() const noexcept { return IsValid(); }

private:
    void Release();

    GLFWwindow* m_Window = nullptr;
    uint32_t m_Width = 0;
    uint32_t m_Height = 0;
    bool m_VSync = true;
    EventCallback m_EventCallback;
};

} // namespace RealityTransformer
