#include "editor/ImGuiLayer.h"

#include "core/Input.h"
#include "core/Logger.h"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <utility>

namespace RealityTransformer {

namespace {

constexpr float kDefaultStudioFontSize = 22.0f;
constexpr float kMinStudioFontSize = 13.0f;
constexpr float kMaxStudioFontSize = 64.0f;

std::string ResolveStudioFontPath(const std::string& iniFilePath) {
    namespace fs = std::filesystem;
    std::error_code ec;

    if (!iniFilePath.empty()) {
        const fs::path candidate = fs::path(iniFilePath).parent_path() / "fonts" / "Roboto-Medium.ttf";
        if (fs::exists(candidate, ec) && fs::is_regular_file(candidate, ec)) {
            return candidate.string();
        }
    }

#ifdef REALITY_ASSETS_DIR
    {
        const fs::path candidate = fs::path(REALITY_ASSETS_DIR) / "fonts" / "Roboto-Medium.ttf";
        if (fs::exists(candidate, ec) && fs::is_regular_file(candidate, ec)) {
            return candidate.string();
        }
    }
#endif

    {
        const fs::path candidate = fs::path("assets") / "fonts" / "Roboto-Medium.ttf";
        if (fs::exists(candidate, ec) && fs::is_regular_file(candidate, ec)) {
            return candidate.string();
        }
    }

    return {};
}

} // namespace

ImGuiLayer::~ImGuiLayer() {
    Shutdown();
}

void ImGuiLayer::SetIniFilePath(std::string path) {
    m_IniFilePath = std::move(path);
    if (!m_IniFilePath.empty()) {
        std::error_code ec;
        const std::filesystem::path p(m_IniFilePath);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path(), ec);
        }
    }
    if (m_Initialized) {
        ImGui::GetIO().IniFilename = m_IniFilePath.empty() ? nullptr : m_IniFilePath.c_str();
    }
}

void ImGuiLayer::EnableDefaultStudioLayout(bool enable) {
    m_DefaultStudioLayout = enable;
}

void ImGuiLayer::RequestResetLayout() {
    m_ResetLayoutRequested = true;
}

void ImGuiLayer::SetExitCallback(std::function<void()> callback) {
    m_ExitCallback = std::move(callback);
}

void ImGuiLayer::SetFontSize(float sizePx) {
    m_FontSize = std::clamp(sizePx, kMinStudioFontSize, kMaxStudioFontSize);
    if (m_Initialized && !m_IniFilePath.empty()) {
        ImGui::MarkIniSettingsDirty();
    }
}

void ImGuiLayer::RegisterSettingsHandler() {
    ImGuiSettingsHandler handler;
    handler.TypeName = "RealityTransformer";
    handler.TypeHash = ImHashStr("RealityTransformer");
    handler.UserData = this;

    handler.ReadOpenFn = [](ImGuiContext*, ImGuiSettingsHandler*, const char* name) -> void* {
        if (name != nullptr && std::strcmp(name, "Settings") == 0) {
            return reinterpret_cast<void*>(static_cast<uintptr_t>(1));
        }
        return nullptr;
    };

    handler.ReadLineFn = [](ImGuiContext*, ImGuiSettingsHandler* h, void* entry, const char* line) {
        if (entry == nullptr || line == nullptr || h->UserData == nullptr) {
            return;
        }
        auto* self = static_cast<ImGuiLayer*>(h->UserData);
        float fVal = 0.0f;
        int iVal = 0;
        if (std::sscanf(line, "FontSize=%f", &fVal) == 1) {
            self->m_FontSize = std::clamp(fVal, kMinStudioFontSize, kMaxStudioFontSize);
        } else if (std::sscanf(line, "SoftwareCursor=%d", &iVal) == 1) {
            self->m_UseSoftwareCursor = (iVal != 0);
        }
    };

    handler.WriteAllFn = [](ImGuiContext*, ImGuiSettingsHandler* h, ImGuiTextBuffer* outBuf) {
        if (h->UserData == nullptr || outBuf == nullptr) {
            return;
        }
        const auto* self = static_cast<const ImGuiLayer*>(h->UserData);
        outBuf->appendf("[%s][Settings]\n", h->TypeName);
        outBuf->appendf("FontSize=%.1f\n", self->m_FontSize);
        outBuf->appendf("SoftwareCursor=%d\n\n", self->m_UseSoftwareCursor ? 1 : 0);
    };

    ImGui::AddSettingsHandler(&handler);
}

void ImGuiLayer::ApplyStyleForFontSize() {
    if (!m_Initialized || !m_DefaultStudioLayout) {
        return;
    }
    const float clamped = std::clamp(m_FontSize, kMinStudioFontSize, kMaxStudioFontSize);
    m_FontSize = clamped;
    if (std::abs(m_AppliedFontSize - clamped) < 0.05f) {
        return;
    }

    ImGuiStyle style;
    ImGui::StyleColorsDark(&style);
    style.WindowRounding = 4.0f;
    style.FrameRounding = 3.0f;
    style.GrabRounding = 3.0f;
    style.Colors[ImGuiCol_WindowBg].w = 0.96f;

    const float uiScale = std::clamp(clamped / 20.0f, 0.9f, 2.0f);
    style.ScaleAllSizes(uiScale);
    style.FontSizeBase = clamped;
    style.FontScaleMain = 1.0f;

    ImGui::GetStyle() = style;
    m_AppliedFontSize = clamped;
}

bool ImGuiLayer::Init(GLFWwindow* window) {
    if (m_Initialized) {
        return true;
    }
    if (window == nullptr) {
        Logger::Error("ImGuiLayer", "Cannot initialize ImGuiLayer with null GLFWwindow");
        return false;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();

    if (m_DefaultStudioLayout) {
        RegisterSettingsHandler();
    }

    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.IniFilename = m_IniFilePath.empty() ? nullptr : m_IniFilePath.c_str();

    // WSL2/WSLg typically ships without X11 cursor themes in /usr/share/icons/, causing
    // GLFW's X11 font cursors to render invisible inside XWayland windows. Render Dear ImGui's
    // crisp GPU cursor (including resize arrows) by default in WSLg interactive Studio.
    m_RunningInWSL = (std::getenv("WSL_DISTRO_NAME") != nullptr) || (std::getenv("WSL_INTEROP") != nullptr);
    m_UseSoftwareCursor = m_RunningInWSL && m_DefaultStudioLayout;
    if (m_RunningInWSL && !m_UseSoftwareCursor) {
        io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
    }
    io.MouseDrawCursor = m_UseSoftwareCursor;

    if (m_DefaultStudioLayout) {
        const std::string fontPath = ResolveStudioFontPath(m_IniFilePath);
        ImFont* loadedFont = nullptr;
        if (!fontPath.empty()) {
            loadedFont = io.Fonts->AddFontFromFileTTF(fontPath.c_str(), 0.0f);
            if (loadedFont != nullptr) {
                Logger::Info("ImGuiLayer", "Loaded scalable UI font: " + fontPath);
            }
        }
        if (loadedFont == nullptr) {
            loadedFont = io.Fonts->AddFontDefaultVector();
        }
        if (loadedFont != nullptr) {
            io.FontDefault = loadedFont;
        }
    }

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 4.0f;
    style.FrameRounding = 3.0f;
    style.GrabRounding = 3.0f;
    style.Colors[ImGuiCol_WindowBg].w = 0.96f;

    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);

    if (!ImGui_ImplGlfw_InitForOpenGL(window, true)) {
        Logger::Error("ImGuiLayer", "ImGui_ImplGlfw_InitForOpenGL failed");
        ImGui::DestroyContext();
        return false;
    }
    if (!ImGui_ImplOpenGL3_Init("#version 460 core")) {
        Logger::Error("ImGuiLayer", "ImGui_ImplOpenGL3_Init failed");
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        return false;
    }

    m_Window = window;
    m_Initialized = true;
    m_AppliedFontSize = 0.0f;
    if (m_DefaultStudioLayout) {
        ApplyStyleForFontSize();
    }
    return true;
}

void ImGuiLayer::Shutdown() {
    if (!m_Initialized) {
        return;
    }
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    m_Window = nullptr;
    m_Initialized = false;
    m_InFrame = false;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindVertexArray(0);
    glUseProgram(0);
}

void ImGuiLayer::BeginFrame() {
    if (!m_Initialized) {
        return;
    }
    ImGuiIO& io = ImGui::GetIO();
    if (m_DefaultStudioLayout) {
        ApplyStyleForFontSize();
        const bool osCursorDisabled = (m_Window != nullptr) &&
            (glfwGetInputMode(m_Window, GLFW_CURSOR) == GLFW_CURSOR_DISABLED);
        io.MouseDrawCursor = m_UseSoftwareCursor && !osCursorDisabled;
        if (m_RunningInWSL) {
            if (m_UseSoftwareCursor) {
                io.ConfigFlags &= ~ImGuiConfigFlags_NoMouseCursorChange;
            } else {
                io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
            }
        }
    }
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    m_InFrame = true;
}

void ImGuiLayer::EndFrame() {
    if (!m_Initialized || !m_InFrame) {
        return;
    }
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    m_InFrame = false;

    // Ensure clean GL state invariant after ImGui draw calls
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindVertexArray(0);
    glUseProgram(0);
    glDisable(GL_SCISSOR_TEST);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
}

void ImGuiLayer::BuildDefaultStudioLayout(unsigned int dockspaceID, float width, float height) {
    ImGui::DockBuilderRemoveNode(dockspaceID);
    ImGui::DockBuilderAddNode(dockspaceID, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dockspaceID, ImVec2(width, height));

    ImGuiID dockMain = dockspaceID;
    const ImGuiID dockLeft = ImGui::DockBuilderSplitNode(dockMain, ImGuiDir_Left, 0.20f, nullptr, &dockMain);
    ImGuiID dockRight = ImGui::DockBuilderSplitNode(dockMain, ImGuiDir_Right, 0.275f, nullptr, &dockMain);
    const ImGuiID dockBottom = ImGui::DockBuilderSplitNode(dockMain, ImGuiDir_Down, 0.32f, nullptr, &dockMain);
    const ImGuiID dockRightBottom = ImGui::DockBuilderSplitNode(dockRight, ImGuiDir_Down, 0.38f, nullptr, &dockRight);

    ImGui::DockBuilderDockWindow("World Model Studio", dockLeft);
    ImGui::DockBuilderDockWindow("Viewport", dockMain);
    ImGui::DockBuilderDockWindow("Render Controls", dockBottom);
    ImGui::DockBuilderDockWindow("Material Editor", dockRight);
    ImGui::DockBuilderDockWindow("Telemetry", dockRightBottom);

    ImGui::DockBuilderFinish(dockspaceID);
}

void ImGuiLayer::BeginDockSpace() {
    if (!m_Initialized || !m_InFrame) {
        return;
    }

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::SetNextWindowViewport(viewport->ID);

    ImGuiWindowFlags hostFlags =
        ImGuiWindowFlags_NoDocking |
        ImGuiWindowFlags_NoTitleBar |
        ImGuiWindowFlags_NoCollapse |
        ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoBringToFrontOnFocus |
        ImGuiWindowFlags_NoNavFocus;

    if (m_DefaultStudioLayout) {
        hostFlags |= ImGuiWindowFlags_MenuBar;
    } else {
        hostFlags |= ImGuiWindowFlags_NoBackground;
    }

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::Begin("RealityTransformerDockSpace", nullptr, hostFlags);
    ImGui::PopStyleVar(3);

    if (m_DefaultStudioLayout && ImGui::BeginMenuBar()) {
        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("Exit", "Esc")) {
                if (m_ExitCallback) {
                    m_ExitCallback();
                } else if (m_Window != nullptr) {
                    glfwSetWindowShouldClose(m_Window, GLFW_TRUE);
                }
            }
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Layout")) {
            if (ImGui::MenuItem("Reset Default Layout")) {
                m_ResetLayoutRequested = true;
            }
            if (!m_IniFilePath.empty() && ImGui::MenuItem("Save Current Layout")) {
                ImGui::SaveIniSettingsToDisk(m_IniFilePath.c_str());
            }
            ImGui::Separator();
            if (ImGui::BeginMenu("Font Size")) {
                float sz = m_FontSize;
                if (ImGui::SliderFloat("Size (px)", &sz, kMinStudioFontSize, kMaxStudioFontSize, "%.0f px")) {
                    SetFontSize(sz);
                }
                constexpr float kPresets[] = { 16.0f, 18.0f, 22.0f, 26.0f, 32.0f };
                for (float p : kPresets) {
                    char label[32];
                    std::snprintf(label, sizeof(label), "%.0f px%s", p, (std::abs(p - kDefaultStudioFontSize) < 0.1f) ? " (Default)" : "");
                    if (ImGui::MenuItem(label, nullptr, std::abs(m_FontSize - p) < 0.5f)) {
                        SetFontSize(p);
                    }
                }
                ImGui::EndMenu();
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Software Cursor (WSLg)", nullptr, &m_UseSoftwareCursor)) {
                if (!m_UseSoftwareCursor && m_Window != nullptr) {
                    glfwSetCursor(m_Window, nullptr);
                    glfwSetInputMode(m_Window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
                }
                if (!m_IniFilePath.empty()) {
                    ImGui::MarkIniSettingsDirty();
                }
            }
            ImGui::EndMenu();
        }
        ImGui::EndMenuBar();
    }

    const ImGuiID dockspaceID = ImGui::GetID("MainDockSpace");
    if (m_DefaultStudioLayout) {
        const ImGuiDockNode* existingNode = ImGui::DockBuilderGetNode(dockspaceID);
        if (m_ResetLayoutRequested || existingNode == nullptr) {
            ImVec2 dockSize = ImGui::GetContentRegionAvail();
            if (dockSize.x < 64.0f || dockSize.y < 64.0f) {
                dockSize = viewport->WorkSize;
            }
            BuildDefaultStudioLayout(dockspaceID, dockSize.x, dockSize.y);
            m_ResetLayoutRequested = false;
            if (!m_IniFilePath.empty()) {
                ImGui::MarkIniSettingsDirty();
            }
        }
    }

    const ImGuiDockNodeFlags dockFlags = m_DefaultStudioLayout
        ? ImGuiDockNodeFlags_None
        : ImGuiDockNodeFlags_PassthruCentralNode;
    ImGui::DockSpace(dockspaceID, ImVec2(0.0f, 0.0f), dockFlags);
    ImGui::End();
}

void ImGuiLayer::EndDockSpace() {
    // Host DockSpace window is closed cleanly inside BeginDockSpace() so editor panels
    // are never nested inside the host window stack. Kept as a no-op for API compatibility.
}

} // namespace RealityTransformer
