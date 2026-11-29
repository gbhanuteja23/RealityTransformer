#include "core/Application.h"

#include "core/Input.h"
#include "core/Logger.h"

#include <utility>
#include <variant>

namespace RealityTransformer {

Application::Application(ApplicationConfig config)
    : m_Config(std::move(config))
{
}

Application::~Application() {
    Shutdown();
}

bool Application::Init() {
    if (m_Initialized) {
        return true;
    }

    m_ExitRequested = false;
    m_Window = Window::Create(m_Config.window);
    if (!m_Window.has_value() || !m_Window->IsValid()) {
        Logger::Fatal("Application", "Failed to create Window");
        m_Window.reset();
        return false;
    }

    m_Window->SetEventCallback([this](const EventVariant& event) {
        if (const auto* resize = std::get_if<WindowResizeEvent>(&event)) {
            OnResize(resize->width, resize->height);
        } else if (std::holds_alternative<WindowCloseEvent>(event)) {
            RequestExit();
        }
        OnEvent(event);
    });

    m_Timer.Reset();
    if (!OnInit()) {
        Logger::Error("Application", "OnInit() returned false");
        m_Window.reset();
        return false;
    }

    m_Initialized = true;
    return true;
}

int Application::Run() {
    if (!m_Initialized && !Init()) {
        return 1;
    }

    while (!m_ExitRequested && m_Window.has_value() && !m_Window->ShouldClose()) {
        Input::BeginFrame();
        m_Window->PollEvents();

        if (m_ExitRequested || m_Window->ShouldClose()) {
            break;
        }

        const float dt = m_Timer.Tick();
        OnUpdate(dt);
        OnRender();
        m_Window->SwapBuffers();

        if (m_Config.maxFrames > 0 && m_Timer.GetFrameCount() >= m_Config.maxFrames) {
            break;
        }
    }

    Shutdown();
    return 0;
}

void Application::Shutdown() {
    if (!m_Initialized) {
        m_Window.reset();
        return;
    }

    OnShutdown();
    m_Window.reset();
    m_Initialized = false;
}

void Application::RequestExit() {
    m_ExitRequested = true;
    if (m_Window.has_value()) {
        m_Window->SetShouldClose(true);
    }
}

} // namespace RealityTransformer
