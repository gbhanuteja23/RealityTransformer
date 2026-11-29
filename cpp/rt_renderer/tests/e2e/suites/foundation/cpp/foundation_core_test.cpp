// Foundation E2E C++ Interface Contract Tests — Feature F4 (Core Platform Subsystem)
// Built iff TARGET RealityTransformerCore (or reality_core) exists.

#include "e2e_gl_helpers.hpp"

#include "core/Events.h"
#include "core/Input.h"
#include "core/Logger.h"
#include "core/Timer.h"
#include "core/Window.h"

#include <glad/gl.h>
#include <GLFW/glfw3.h>

#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <thread>
#include <variant>

namespace {

using namespace RealityTransformer;

std::string ParseCaseArg(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--case") {
            return argv[i + 1];
        }
    }
    return {};
}

WindowSpec HiddenSpec(const char* title, uint32_t w = 320, uint32_t h = 240) {
    WindowSpec spec;
    spec.title = title;
    spec.width = w;
    spec.height = h;
    spec.visible = false;
    spec.debugContext = true;
    return spec;
}

int Run_F4_T1_02() {
    auto win = Window::Create(HiddenSpec("E2E_F4_T1_02"));
    if (!win || !win->GetNativeWindow()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    GLint major = 0, minor = 0, profile = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);
    glGetIntegerv(GL_CONTEXT_PROFILE_MASK, &profile);

    if (major < 4 || (major == 4 && minor < 6)) {
        std::cerr << "OpenGL version < 4.6: " << major << "." << minor << "\n";
        return 1;
    }
    if ((profile & GL_CONTEXT_CORE_PROFILE_BIT) == 0) {
        std::cerr << "Context is not OpenGL Core Profile (mask=" << profile << ")\n";
        return 1;
    }
    return E2E::AssertCleanGLState("F4_T1_02") ? 0 : 1;
}

int Run_F4_T1_03() {
    auto win = Window::Create(HiddenSpec("E2E_F4_T1_03"));
    if (!win || !win->GetNativeWindow()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    GLFWwindow* native = win->GetNativeWindow();
    for (int i = 0; i < 3; ++i) {
        win->PollEvents();
        win->SwapBuffers();
    }
    glfwSetWindowShouldClose(native, GLFW_TRUE);
    if (!win->ShouldClose()) {
        std::cerr << "Window::ShouldClose() did not transition to true\n";
        return 1;
    }
    return E2E::AssertCleanGLState("F4_T1_03") ? 0 : 1;
}

int Run_F4_T1_04() {
    auto win = Window::Create(HiddenSpec("E2E_F4_T1_04"));
    if (!win) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    Logger::Info("E2E", "Foundation F4_T1_04 INFO check");
    Logger::Warn("E2E", "Foundation F4_T1_04 WARN check");
    Logger::Error("E2E", "Foundation F4_T1_04 ERROR check");

    const char* vendor = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
    const char* renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    const char* version = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    std::cout << "INFO GL Vendor=" << (vendor ? vendor : "null")
              << " Renderer=" << (renderer ? renderer : "null")
              << " Version=" << (version ? version : "null") << "\n";

    return (vendor && version && E2E::AssertCleanGLState("F4_T1_04")) ? 0 : 1;
}

int Run_F4_T1_05() {
    auto win = Window::Create(HiddenSpec("E2E_F4_T1_05"));
    if (!win) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    Input::Init(win->GetNativeWindow());
    Timer timer;
    timer.Reset();
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    float dt = timer.Tick(0.5f);
    double elapsed = timer.GetElapsedSeconds();

    if (dt < 0.015f || dt > 0.5f || elapsed < static_cast<double>(dt)) {
        std::cerr << "Timer out of expected bounds: dt=" << dt << " elapsed=" << elapsed << "\n";
        Input::Shutdown();
        return 1;
    }

    Input::BeginFrame();
    Input::SetViewportFocused(true);
    Input::SetViewportHovered(true);
    (void)Input::IsKeyDown(GLFW_KEY_W);
    (void)Input::IsMouseButtonDown(GLFW_MOUSE_BUTTON_RIGHT);
    (void)Input::GetMouseDelta();
    (void)Input::GetScrollDelta();
    Input::Shutdown();

    return 0;
}

int Run_F4_T2_03() {
    auto win = Window::Create(HiddenSpec("E2E_F4_T2_03"));
    if (!win || !win->GetNativeWindow()) {
        std::cerr << "Window::Create returned empty optional cleanly without DISPLAY\n";
        return 2;
    }
    std::cerr << "Window::Create unexpectedly succeeded without DISPLAY\n";
    return 0;
}

int Run_F4_T2_04() {
    auto win = Window::Create(HiddenSpec("E2E_F4_T2_04", 640, 480));
    if (!win || !win->GetNativeWindow()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    uint32_t observedW = 0;
    uint32_t observedH = 0;
    bool sawResize = false;
    win->SetEventCallback([&](const EventVariant& ev) {
        if (const auto* resize = std::get_if<WindowResizeEvent>(&ev)) {
            sawResize = true;
            observedW = resize->width;
            observedH = resize->height;
        }
    });

    glfwSetWindowSize(win->GetNativeWindow(), 1920, 1080);
    for (int i = 0; i < 10 && (!sawResize || observedW == 0); ++i) {
        win->PollEvents();
        if (!sawResize) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    if (!sawResize || observedW != 1920 || observedH != 1080 ||
        win->GetWidth() != 1920 || win->GetHeight() != 1080) {
        std::cerr << "Resize to 1920x1080 did not update callback/dimensions: "
                  << "sawResize=" << sawResize
                  << " observed=" << observedW << "x" << observedH
                  << " win=" << win->GetWidth() << "x" << win->GetHeight() << "\n";
        return 1;
    }

    // Exercise 0x0 resize/minimized dimensions and verify GetAspectRatio() safety
    glfwSetWindowSize(win->GetNativeWindow(), 0, 0);
    win->PollEvents();
    const float aspectZero = win->GetAspectRatio();
    if (!std::isfinite(aspectZero) || aspectZero <= 0.0f) {
        std::cerr << "GetAspectRatio() unsafe after 0x0 resize: " << aspectZero << "\n";
        return 1;
    }

    // Verify Window::Create with 0x0 dimensions handles zero safely without crash/div-by-zero
    {
        auto zeroWin = Window::Create(HiddenSpec("E2E_F4_T2_04_Zero", 0, 0));
        if (!zeroWin || !zeroWin->IsValid()) {
            std::cerr << "Window::Create with 0x0 dimensions failed\n";
            return 1;
        }
        const float zAspect = zeroWin->GetAspectRatio();
        if (!std::isfinite(zAspect) || zAspect <= 0.0f) {
            std::cerr << "GetAspectRatio() unsafe on 0x0 Window::Create: " << zAspect << "\n";
            return 1;
        }
    }
    glfwMakeContextCurrent(win->GetNativeWindow());

    glfwSetWindowSize(win->GetNativeWindow(), 640, 480);
    win->PollEvents();
    const float aspectRestored = win->GetAspectRatio();
    if (!std::isfinite(aspectRestored) || aspectRestored <= 0.0f) {
        std::cerr << "GetAspectRatio() unsafe after restoring 640x480: " << aspectRestored << "\n";
        return 1;
    }

    return E2E::AssertCleanGLState("F4_T2_04") ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string caseId = ParseCaseArg(argc, argv);
    if (caseId == "F4_T1_02") return Run_F4_T1_02();
    if (caseId == "F4_T1_03") return Run_F4_T1_03();
    if (caseId == "F4_T1_04") return Run_F4_T1_04();
    if (caseId == "F4_T1_05") return Run_F4_T1_05();
    if (caseId == "F4_T2_03") return Run_F4_T2_03();
    if (caseId == "F4_T2_04") return Run_F4_T2_04();

    std::cerr << "Unknown or missing --case argument: '" << caseId << "'\n";
    return 2;
}
