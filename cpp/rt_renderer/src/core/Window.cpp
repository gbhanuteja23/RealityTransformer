#include "core/Window.h"

#include "core/Input.h"
#include "core/Logger.h"

#include <glad/gl.h>
#include <GLFW/glfw3.h>

#include <atomic>
#include <cstdlib>
#include <sstream>
#include <utility>

namespace RealityTransformer {

namespace {

std::atomic<int> g_WindowCount{ 0 };

void GLFWErrorCallback(int error, const char* description) {
    std::ostringstream oss;
    oss << "GLFW Error (" << error << "): " << (description ? description : "unknown");
    Logger::Error("GLFW", oss.str());
}

void GLAD_API_PTR GLDebugMessageCallbackFn(
    GLenum source,
    GLenum type,
    GLuint id,
    GLenum severity,
    GLsizei /*length*/,
    const GLchar* message,
    const void* /*userParam*/)
{
    if (severity == GL_DEBUG_SEVERITY_NOTIFICATION) {
        return;
    }

    std::ostringstream oss;
    oss << "[source=0x" << std::hex << source
        << ", type=0x" << type
        << ", id=" << std::dec << id << "] "
        << (message ? message : "");

    switch (severity) {
        case GL_DEBUG_SEVERITY_HIGH:
            Logger::Error("OpenGL", oss.str());
            break;
        case GL_DEBUG_SEVERITY_MEDIUM:
            Logger::Warn("OpenGL", oss.str());
            break;
        case GL_DEBUG_SEVERITY_LOW:
        default:
            Logger::Info("OpenGL", oss.str());
            break;
    }
}

const char* SafeGLString(GLenum name) {
    const GLubyte* str = glGetString(name);
    return str ? reinterpret_cast<const char*>(str) : "<unknown>";
}

} // namespace

Window::~Window() {
    Release();
}

Window::Window(Window&& other) noexcept
    : m_Window(std::exchange(other.m_Window, nullptr))
    , m_Width(std::exchange(other.m_Width, 0))
    , m_Height(std::exchange(other.m_Height, 0))
    , m_VSync(std::exchange(other.m_VSync, true))
    , m_EventCallback(std::move(other.m_EventCallback))
{
    if (m_Window != nullptr) {
        glfwSetWindowUserPointer(m_Window, this);
    }
}

Window& Window::operator=(Window&& other) noexcept {
    if (this != &other) {
        Release();
        m_Window = std::exchange(other.m_Window, nullptr);
        m_Width = std::exchange(other.m_Width, 0);
        m_Height = std::exchange(other.m_Height, 0);
        m_VSync = std::exchange(other.m_VSync, true);
        m_EventCallback = std::move(other.m_EventCallback);
        if (m_Window != nullptr) {
            glfwSetWindowUserPointer(m_Window, this);
        }
    }
    return *this;
}

void Window::Release() {
    if (m_Window != nullptr) {
        Input::OnWindowDestroyed(m_Window);
        glfwSetWindowUserPointer(m_Window, nullptr);
        glfwDestroyWindow(m_Window);
        m_Window = nullptr;
        if (g_WindowCount.fetch_sub(1) == 1) {
            Input::Shutdown();
            glfwTerminate();
        }
    }
}

std::optional<Window> Window::Create(const WindowSpec& spec) {
#ifdef __linux__
    if (!std::getenv("MESA_GL_VERSION_OVERRIDE")) {
        setenv("MESA_GL_VERSION_OVERRIDE", "4.6", 0);
    }
    if (!std::getenv("MESA_GLSL_VERSION_OVERRIDE")) {
        setenv("MESA_GLSL_VERSION_OVERRIDE", "460", 0);
    }
#endif

    if (g_WindowCount.load() == 0) {
        glfwSetErrorCallback(GLFWErrorCallback);
        if (glfwInit() != GLFW_TRUE) {
            Logger::Fatal("Window", "glfwInit() failed");
            return std::nullopt;
        }
    }

    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, spec.glMajor);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, spec.glMinor);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    glfwWindowHint(GLFW_VISIBLE, spec.visible ? GLFW_TRUE : GLFW_FALSE);
    glfwWindowHint(GLFW_MAXIMIZED, (spec.visible && spec.maximized) ? GLFW_TRUE : GLFW_FALSE);
    glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, spec.debugContext ? GLFW_TRUE : GLFW_FALSE);

    const int reqW = spec.width > 0 ? static_cast<int>(spec.width) : 1;
    const int reqH = spec.height > 0 ? static_cast<int>(spec.height) : 1;
    GLFWwindow* nativeWindow = glfwCreateWindow(reqW, reqH, spec.title.c_str(), nullptr, nullptr);
    if (nativeWindow == nullptr) {
        Logger::Fatal("Window", "glfwCreateWindow() failed");
        if (g_WindowCount.load() == 0) {
            glfwTerminate();
        }
        return std::nullopt;
    }

    g_WindowCount.fetch_add(1);
    glfwMakeContextCurrent(nativeWindow);

    const int glVersion = gladLoadGL(glfwGetProcAddress);
    if (glVersion == 0) {
        Logger::Fatal("Window", "gladLoadGL(glfwGetProcAddress) failed");
        glfwDestroyWindow(nativeWindow);
        if (g_WindowCount.fetch_sub(1) == 1) {
            glfwTerminate();
        }
        return std::nullopt;
    }

    Window result;
    result.m_Window = nativeWindow;

    int fbW = 0;
    int fbH = 0;
    glfwGetFramebufferSize(nativeWindow, &fbW, &fbH);
    result.m_Width = fbW > 0 ? static_cast<uint32_t>(fbW) : spec.width;
    result.m_Height = fbH > 0 ? static_cast<uint32_t>(fbH) : spec.height;
    glViewport(0, 0, static_cast<GLsizei>(result.m_Width), static_cast<GLsizei>(result.m_Height));

    {
        std::ostringstream oss;
        oss << "OpenGL Context Initialized"
            << " | Vendor: " << SafeGLString(GL_VENDOR)
            << " | Renderer: " << SafeGLString(GL_RENDERER)
            << " | Version: " << SafeGLString(GL_VERSION)
            << " | GLSL: " << SafeGLString(GL_SHADING_LANGUAGE_VERSION);
        Logger::Info("Window", oss.str());
    }

    if (spec.debugContext && (GLAD_GL_KHR_debug || GLAD_GL_VERSION_4_3) && glDebugMessageCallback != nullptr) {
        glEnable(GL_DEBUG_OUTPUT);
        glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
        glDebugMessageCallback(GLDebugMessageCallbackFn, nullptr);
        if (glDebugMessageControl != nullptr) {
            glDebugMessageControl(GL_DONT_CARE, GL_DONT_CARE, GL_DEBUG_SEVERITY_NOTIFICATION, 0, nullptr, GL_FALSE);
        }
    }

    Input::Init(nativeWindow);
    glfwSetWindowUserPointer(nativeWindow, &result);

    glfwSetFramebufferSizeCallback(nativeWindow, [](GLFWwindow* win, int width, int height) {
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(win));
        if (!self) {
            return;
        }
        self->m_Width = width > 0 ? static_cast<uint32_t>(width) : 0u;
        self->m_Height = height > 0 ? static_cast<uint32_t>(height) : 0u;
        if (width > 0 && height > 0) {
            glViewport(0, 0, width, height);
        }
        if (self->m_EventCallback) {
            self->m_EventCallback(WindowResizeEvent{ self->m_Width, self->m_Height });
        }
    });

    glfwSetWindowCloseCallback(nativeWindow, [](GLFWwindow* win) {
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(win));
        if (self && self->m_EventCallback) {
            self->m_EventCallback(WindowCloseEvent{});
        }
    });

    glfwSetKeyCallback(nativeWindow, [](GLFWwindow* win, int key, int scancode, int action, int mods) {
        Input::OnKeyEvent(key, action);
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(win));
        if (self && self->m_EventCallback) {
            self->m_EventCallback(KeyEvent{ key, scancode, action, mods });
        }
    });

    glfwSetMouseButtonCallback(nativeWindow, [](GLFWwindow* win, int button, int action, int mods) {
        Input::OnMouseButtonEvent(button, action);
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(win));
        if (self && self->m_EventCallback) {
            self->m_EventCallback(MouseButtonEvent{ button, action, mods });
        }
    });

    glfwSetCursorPosCallback(nativeWindow, [](GLFWwindow* win, double x, double y) {
        const glm::vec2 prevDelta = Input::GetMouseDelta();
        Input::OnCursorPosEvent(x, y);
        const glm::vec2 stepDelta = Input::GetMouseDelta() - prevDelta;
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(win));
        if (self && self->m_EventCallback) {
            self->m_EventCallback(MouseMovedEvent{
                x, y,
                static_cast<double>(stepDelta.x),
                static_cast<double>(stepDelta.y)
            });
        }
    });

    glfwSetScrollCallback(nativeWindow, [](GLFWwindow* win, double xOffset, double yOffset) {
        Input::OnScrollEvent(xOffset, yOffset);
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(win));
        if (self && self->m_EventCallback) {
            self->m_EventCallback(MouseScrolledEvent{ xOffset, yOffset });
        }
    });

    result.SetVSync(spec.vsync);
    return result;
}

float Window::GetAspectRatio() const noexcept {
    if (m_Height == 0) {
        return 1.0f;
    }
    return static_cast<float>(m_Width) / static_cast<float>(m_Height);
}

void Window::SetVSync(bool enabled) {
    m_VSync = enabled;
    if (m_Window != nullptr) {
        glfwSwapInterval(enabled ? 1 : 0);
    }
}

void Window::SetTitle(std::string_view title) {
    if (m_Window != nullptr) {
        std::string titleStr(title);
        glfwSetWindowTitle(m_Window, titleStr.c_str());
    }
}

void Window::PollEvents() {
    glfwPollEvents();
}

void Window::SwapBuffers() {
    if (m_Window != nullptr) {
        glfwSwapBuffers(m_Window);
    }
}

bool Window::ShouldClose() const {
    return m_Window == nullptr || glfwWindowShouldClose(m_Window) == GLFW_TRUE;
}

void Window::SetShouldClose(bool value) {
    if (m_Window != nullptr) {
        glfwSetWindowShouldClose(m_Window, value ? GLFW_TRUE : GLFW_FALSE);
    }
}

void Window::SetEventCallback(EventCallback callback) {
    m_EventCallback = std::move(callback);
}

} // namespace RealityTransformer
