#pragma once

struct GLFWwindow;

namespace RealityTransformer {

class ImGuiLayer {
public:
    ImGuiLayer() = default;
    ~ImGuiLayer();

    ImGuiLayer(const ImGuiLayer&) = delete;
    ImGuiLayer& operator=(const ImGuiLayer&) = delete;

    bool Init(GLFWwindow* window);
    void Shutdown();

    void BeginFrame();
    void EndFrame();

    void BeginDockSpace();
    void EndDockSpace();

    bool IsInitialized() const noexcept { return m_Initialized; }

private:
    GLFWwindow* m_Window = nullptr;
    bool m_Initialized = false;
    bool m_InFrame = false;
};

} // namespace RealityTransformer
