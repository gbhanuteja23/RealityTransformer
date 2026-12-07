#pragma once

#include "rhi/Texture2D.h"

#include <functional>
#include <optional>
#include <string>

struct GLFWwindow;

namespace RealityTransformer {

struct StageMenuCallbacks {
    std::function<void()> onOpenUsda;
    std::function<void()> onSaveUsda;
    std::function<void()> onCaptureFromViewport;
    std::function<void()> onNewEmptyStage;
    std::function<void()> onLoadSampleRoverArena;
    std::function<void()> onLoadSampleZUpRobotics;
    std::function<void()> onLoadSampleHalTejasAirbase;
    std::function<void()> onLoadBuiltinLiveWM;
    std::function<void()> onLoadBuiltinHalTejasLive;
    std::function<void()> onLoadBuiltinCornell;
    std::function<bool()> isStateBridgeRunning;
    std::function<std::string()> getStateBridgeEndpoint;
    std::function<void(bool)> onToggleStateBridge;
};

class ImGuiLayer {
public:
    ImGuiLayer() = default;
    ~ImGuiLayer();

    ImGuiLayer(const ImGuiLayer&) = delete;
    ImGuiLayer& operator=(const ImGuiLayer&) = delete;

    void SetIniFilePath(std::string path);
    void EnableDefaultStudioLayout(bool enable = true);
    void RequestResetLayout();
    void SetExitCallback(std::function<void()> callback);
    void SetStageMenuCallbacks(StageMenuCallbacks callbacks);
    void SetFontSize(float sizePx);
    float GetFontSize() const noexcept { return m_FontSize; }

    bool Init(GLFWwindow* window);
    void Shutdown();

    void BeginFrame();
    void EndFrame();

    void BeginDockSpace();
    void EndDockSpace();

    bool IsInitialized() const noexcept { return m_Initialized; }

private:
    void BuildDefaultStudioLayout(unsigned int dockspaceID, float width, float height);
    void ApplyStyleForFontSize();
    void RegisterSettingsHandler();
    void LoadBrandAssets(GLFWwindow* window);

    GLFWwindow* m_Window = nullptr;
    bool m_Initialized = false;
    bool m_InFrame = false;
    bool m_DefaultStudioLayout = false;
    bool m_ResetLayoutRequested = false;
    bool m_RunningInWSL = false;
    bool m_UseSoftwareCursor = false;
    float m_FontSize = 22.0f;
    float m_AppliedFontSize = 0.0f;
    std::string m_IniFilePath;
    std::function<void()> m_ExitCallback;
    StageMenuCallbacks m_StageMenu;
    std::optional<Texture2D> m_BrandLogo;
};

} // namespace RealityTransformer
