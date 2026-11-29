#pragma once

#include "core/Events.h"
#include "core/Timer.h"
#include "core/Window.h"

#include <cstdint>
#include <optional>

namespace RealityTransformer {

struct ApplicationConfig {
    WindowSpec window;
    uint64_t maxFrames = 0; // 0 = run until window close
};

class Application {
public:
    explicit Application(ApplicationConfig config = {});
    virtual ~Application();

    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    bool Init();
    int Run();
    void Shutdown();
    void RequestExit();

    Window& GetWindow() { return *m_Window; }
    const Window& GetWindow() const { return *m_Window; }
    const Timer& GetTimer() const noexcept { return m_Timer; }

protected:
    virtual bool OnInit() { return true; }
    virtual void OnShutdown() {}
    virtual void OnResize(uint32_t width, uint32_t height) {
        (void)width;
        (void)height;
    }
    virtual void OnUpdate(float deltaTime) { (void)deltaTime; }
    virtual void OnRender() {}
    virtual void OnEvent(const EventVariant& event) { (void)event; }

private:
    ApplicationConfig m_Config;
    std::optional<Window> m_Window;
    Timer m_Timer;
    bool m_Initialized = false;
    bool m_ExitRequested = false;
};

} // namespace RealityTransformer
