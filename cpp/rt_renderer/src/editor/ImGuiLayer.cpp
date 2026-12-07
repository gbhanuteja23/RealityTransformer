#include "editor/ImGuiLayer.h"

#include "core/Input.h"
#include "core/Logger.h"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <stb/stb_image.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <utility>
#include <vector>

namespace RealityTransformer {

namespace {

constexpr float kDefaultStudioFontSize = 22.0f;
constexpr float kMinStudioFontSize = 13.0f;
constexpr float kMaxStudioFontSize = 64.0f;

std::string ResolveStudioAssetPath(const std::string& iniFilePath, const std::string& relativeSubpath) {
    namespace fs = std::filesystem;
    std::error_code ec;

    if (!iniFilePath.empty()) {
        const fs::path candidate = fs::path(iniFilePath).parent_path() / relativeSubpath;
        if (fs::exists(candidate, ec) && fs::is_regular_file(candidate, ec)) {
            return candidate.string();
        }
    }

#ifdef REALITY_ASSETS_DIR
    {
        const fs::path candidate = fs::path(REALITY_ASSETS_DIR) / relativeSubpath;
        if (fs::exists(candidate, ec) && fs::is_regular_file(candidate, ec)) {
            return candidate.string();
        }
    }
#endif

    {
        const fs::path candidate = fs::path("assets") / relativeSubpath;
        if (fs::exists(candidate, ec) && fs::is_regular_file(candidate, ec)) {
            return candidate.string();
        }
    }

    return {};
}

std::string ResolveStudioFontPath(const std::string& iniFilePath) {
    return ResolveStudioAssetPath(iniFilePath, "fonts/Roboto-Medium.ttf");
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

void ImGuiLayer::SetStageMenuCallbacks(StageMenuCallbacks callbacks) {
    m_StageMenu = std::move(callbacks);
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

void ImGuiLayer::LoadBrandAssets(GLFWwindow* window) {
    // 1. Set OS window & taskbar App Icon (multi-resolution RGBA via GLFW)
    if (window != nullptr) {
        static constexpr std::array<const char*, 3> kIconCandidates = {
            "icons/realitytransformer_logo.png",
            "icons/realitytransformer_logo_64.png",
            "icons/realitytransformer_logo_32.png"
        };

        std::vector<GLFWimage> glfwImages;
        std::vector<unsigned char*> ownedPixels;
        stbi_set_flip_vertically_on_load(0);

        for (const char* rel : kIconCandidates) {
            const std::string path = ResolveStudioAssetPath(m_IniFilePath, rel);
            if (path.empty()) {
                continue;
            }
            int w = 0;
            int h = 0;
            int ch = 0;
            unsigned char* pixels = stbi_load(path.c_str(), &w, &h, &ch, 4);
            if (pixels != nullptr && w > 0 && h > 0) {
                GLFWimage img{};
                img.width = w;
                img.height = h;
                img.pixels = pixels;
                glfwImages.push_back(img);
                ownedPixels.push_back(pixels);
            } else if (pixels != nullptr) {
                stbi_image_free(pixels);
            }
        }

        if (!glfwImages.empty()) {
            glfwSetWindowIcon(window, static_cast<int>(glfwImages.size()), glfwImages.data());
            Logger::Info("ImGuiLayer", "Applied RealityTransformer application icon (" +
                std::to_string(glfwImages.size()) + " mip sizes)");
        }
        for (unsigned char* p : ownedPixels) {
            stbi_image_free(p);
        }
    }

    // 2. Load mipmapped OpenGL texture for the Studio brand header bar
    const std::string logoPath = ResolveStudioAssetPath(m_IniFilePath, "icons/realitytransformer_logo.png");
    if (!logoPath.empty()) {
        auto tex = Texture2D::LoadFromFile(logoPath, false, false, TextureFilter::LinearMipmapLinear);
        if (tex.has_value() && tex->IsValid()) {
            m_BrandLogo = std::move(*tex);
            Logger::Info("ImGuiLayer", "Loaded Studio brand logo texture: " + logoPath);
        }
    }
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
        LoadBrandAssets(window);
    }
    return true;
}

void ImGuiLayer::Shutdown() {
    if (!m_Initialized) {
        return;
    }
    m_BrandLogo.reset();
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
    ImGui::DockBuilderDockWindow("Stage", dockRight);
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
    const ImVec2 baseFramePad = ImGui::GetStyle().FramePadding;
    if (m_DefaultStudioLayout) {
        ImGui::PushStyleColor(ImGuiCol_MenuBarBg, ImVec4(0.055f, 0.078f, 0.130f, 1.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(baseFramePad.x, baseFramePad.y + 5.0f));
    }
    ImGui::Begin("RealityTransformerDockSpace", nullptr, hostFlags);
    ImGui::PopStyleVar(3);

    if (m_DefaultStudioLayout && ImGui::BeginMenuBar()) {
        const ImRect menuRect = ImGui::GetCurrentWindow()->MenuBarRect();
        const ImVec2 barMin = menuRect.Min;
        const float barWidth = menuRect.GetWidth();
        const float barHeight = menuRect.GetHeight();
        ImDrawList* drawList = ImGui::GetWindowDrawList();

        // Subtle cyan -> indigo -> magenta bottom accent line cleanly along the bottom edge
        const float accentY = menuRect.Max.y - 2.0f;
        const float midX = barMin.x + barWidth * 0.5f;
        const ImU32 colCyan = IM_COL32(56, 189, 248, 220);
        const ImU32 colIndigo = IM_COL32(99, 102, 241, 220);
        const ImU32 colMagenta = IM_COL32(244, 114, 182, 210);
        drawList->AddRectFilledMultiColor(
            ImVec2(barMin.x, accentY), ImVec2(midX, menuRect.Max.y),
            colCyan, colIndigo, colIndigo, colCyan);
        drawList->AddRectFilledMultiColor(
            ImVec2(midX, accentY), ImVec2(menuRect.Max.x, menuRect.Max.y),
            colIndigo, colMagenta, colMagenta, colIndigo);

        const bool hasLogo = m_BrandLogo.has_value() && m_BrandLogo->IsValid();
        const ImTextureID logoTex = hasLogo
            ? static_cast<ImTextureID>(static_cast<uintptr_t>(m_BrandLogo->GetID()))
            : static_cast<ImTextureID>(0);

        if (ImGui::BeginMenu("File")) {
            if (m_StageMenu.onOpenUsda && ImGui::MenuItem("Open Stage (.usda)...")) {
                m_StageMenu.onOpenUsda();
            }
            if (m_StageMenu.onSaveUsda && ImGui::MenuItem("Save / Export Stage (.usda)...")) {
                m_StageMenu.onSaveUsda();
            }
            if (m_StageMenu.onOpenUsda || m_StageMenu.onSaveUsda) {
                ImGui::Separator();
            }
            if (ImGui::MenuItem("Exit", "Esc")) {
                if (m_ExitCallback) {
                    m_ExitCallback();
                } else if (m_Window != nullptr) {
                    glfwSetWindowShouldClose(m_Window, GLFW_TRUE);
                }
            }
            ImGui::EndMenu();
        }
        if (m_StageMenu.onOpenUsda && ImGui::BeginMenu("Stage")) {
            if (ImGui::MenuItem("Open Stage (.usda)...")) {
                m_StageMenu.onOpenUsda();
            }
            if (m_StageMenu.onSaveUsda && ImGui::MenuItem("Save / Export Viewport as .usda...")) {
                m_StageMenu.onSaveUsda();
            }
            ImGui::Separator();
            if (m_StageMenu.onCaptureFromViewport && ImGui::MenuItem("Create Stage from Viewport")) {
                m_StageMenu.onCaptureFromViewport();
            }
            if (m_StageMenu.onNewEmptyStage && ImGui::MenuItem("New Empty Stage")) {
                m_StageMenu.onNewEmptyStage();
            }
            ImGui::Separator();
            if (ImGui::BeginMenu("Built-in Sample Stages")) {
                if (m_StageMenu.onLoadSampleRoverArena && ImGui::MenuItem("Rover Arena (Y-up .usda)")) {
                    m_StageMenu.onLoadSampleRoverArena();
                }
                if (m_StageMenu.onLoadSampleZUpRobotics && ImGui::MenuItem("Z-Up Robotics Test (Z-up .usda)")) {
                    m_StageMenu.onLoadSampleZUpRobotics();
                }
                if (m_StageMenu.onLoadSampleHalTejasAirbase && ImGui::MenuItem("HAL Tejas Airbase (Y-up .usda)")) {
                    m_StageMenu.onLoadSampleHalTejasAirbase();
                }
                ImGui::Separator();
                if (m_StageMenu.onLoadBuiltinHalTejasLive && ImGui::MenuItem("HAL Tejas Flight (Live Jolt + ONNX)")) {
                    m_StageMenu.onLoadBuiltinHalTejasLive();
                }
                if (m_StageMenu.onLoadBuiltinLiveWM && ImGui::MenuItem("RoverPusher3D (Live Jolt + ONNX)")) {
                    m_StageMenu.onLoadBuiltinLiveWM();
                }
                if (m_StageMenu.onLoadBuiltinCornell && ImGui::MenuItem("Cornell Box (Path Traced)")) {
                    m_StageMenu.onLoadBuiltinCornell();
                }
                ImGui::EndMenu();
            }
            if (m_StageMenu.isStateBridgeRunning && m_StageMenu.onToggleStateBridge) {
                ImGui::Separator();
                bool bridgeOn = m_StageMenu.isStateBridgeRunning();
                const std::string ep = m_StageMenu.getStateBridgeEndpoint ? m_StageMenu.getStateBridgeEndpoint() : "127.0.0.1:5555";
                const std::string label = "Python State Bridge (UDP " + ep + ")";
                if (ImGui::MenuItem(label.c_str(), nullptr, &bridgeOn)) {
                    m_StageMenu.onToggleStateBridge(bridgeOn);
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

        // Centered highlighted "RealityTransformer STUDIO" brand heading
        const float menuEndX = ImGui::GetCursorPosX();
        const float titleFontSize = std::clamp(m_FontSize * 1.10f, 15.0f, 64.0f);
        ImGui::PushFont(nullptr, titleFontSize);
        const char* kBrandMain = "RealityTransformer";
        const char* kBrandSub = "STUDIO";
        const ImVec2 mainSize = ImGui::CalcTextSize(kBrandMain);
        const ImVec2 subSize = ImGui::CalcTextSize(kBrandSub);
        const float gap = 8.0f;
        const float pillPadX = 14.0f;
        const float usableH = std::max(16.0f, barHeight - 2.0f);
        const float emblemSize = std::max(14.0f, usableH - 10.0f);
        const float emblemW = hasLogo ? (emblemSize + 8.0f) : 0.0f;
        const float contentW = emblemW + mainSize.x + gap + subSize.x;
        const float pillW = contentW + pillPadX * 2.0f;
        const float pillX = (barWidth - pillW) * 0.5f;

        if (pillX > menuEndX + 16.0f) {
            const ImVec2 pillMin(barMin.x + pillX, barMin.y + 3.0f);
            const ImVec2 pillMax(barMin.x + pillX + pillW, menuRect.Max.y - 5.0f);
            drawList->AddRectFilled(pillMin, pillMax, IM_COL32(17, 29, 54, 235), 7.0f);
            drawList->AddRect(pillMin, pillMax, IM_COL32(56, 189, 248, 175), 7.0f, 0, 1.5f);

            const float pillCenterY = (pillMin.y + pillMax.y) * 0.5f;
            float drawX = pillMin.x + pillPadX;
            if (hasLogo) {
                const ImVec2 imgMin(drawX, pillCenterY - emblemSize * 0.5f);
                const ImVec2 imgMax(drawX + emblemSize, pillCenterY + emblemSize * 0.5f);
                drawList->AddImage(logoTex, imgMin, imgMax);
                drawX += emblemSize + 8.0f;
            }

            const float textScreenY = pillCenterY - mainSize.y * 0.5f;
            drawList->AddText(ImGui::GetFont(), titleFontSize, ImVec2(drawX, textScreenY),
                IM_COL32(248, 250, 252, 255), kBrandMain);
            drawList->AddText(ImGui::GetFont(), titleFontSize, ImVec2(drawX + mainSize.x + gap, textScreenY),
                IM_COL32(56, 189, 248, 255), kBrandSub);
        }
        ImGui::PopFont();

        // Subtle right-aligned engine stack tag when space permits
        const char* kStackTag = "v1.0.1  |  OpenUSD  |  OpenGL 4.6  |  Jolt + ONNX";
        const float tagFontSize = std::clamp(m_FontSize * 0.82f, 12.0f, 48.0f);
        ImGui::PushFont(nullptr, tagFontSize);
        const ImVec2 tagSize = ImGui::CalcTextSize(kStackTag);
        const float tagX = barWidth - tagSize.x - 14.0f;
        if (tagX > pillX + pillW + 24.0f) {
            const float tagScreenY = barMin.y + (usableH - tagSize.y) * 0.5f;
            drawList->AddText(ImGui::GetFont(), tagFontSize, ImVec2(barMin.x + tagX, tagScreenY),
                IM_COL32(148, 171, 204, 235), kStackTag);
        }
        ImGui::PopFont();

        ImGui::EndMenuBar();
    }
    if (m_DefaultStudioLayout) {
        ImGui::PopStyleVar(1);
        ImGui::PopStyleColor(1);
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
