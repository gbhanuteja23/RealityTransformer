#include "core/Application.h"
#include "core/Input.h"
#include "core/Logger.h"
#include "core/Window.h"
#include "editor/ControlsPanel.h"
#include "editor/ImGuiLayer.h"
#include "editor/MaterialEditorPanel.h"
#include "editor/StageFileDialog.h"
#include "editor/StagePanel.h"
#include "editor/TelemetryPanel.h"
#include "editor/ViewportPanel.h"
#include "editor/WorldModelPanel.h"
#include "pathtracer/PathTracer.h"
#include "renderer/ViewportRenderer.h"
#include "rhi/Buffer.h"
#include "rhi/ComputeShader.h"
#include "rhi/Framebuffer.h"
#include "rhi/GLCheck.h"
#include "rhi/Shader.h"
#include "rhi/Texture2D.h"
#include "rhi/VertexArray.h"
#include "scene/BuiltinScenes.h"
#include "scene/Scene.h"
#include "stage/StageManager.h"
#include "worldmodel/WorldModelBridge.h"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <imgui.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct CLIOptions {
    bool showHelp = false;
    bool verifyOnly = false;
    bool headless = false;
    bool forceVisible = false;
    bool resetLayout = false;
    bool widthExplicit = false;
    bool heightExplicit = false;
    uint64_t maxFrames = 0;
    uint32_t width = 1280;
    uint32_t height = 720;
    uint32_t samplesPerFrame = 2;
    std::string sceneArg = "cornell";
    std::string modeArg = "pathtraced";
    std::string screenshotArg;
    std::string onnxArg;
    std::string pilotArg;
    std::string replayArg;
    std::string regimeArg = "hifi";
    std::string layoutIniArg;
    std::string stageArg;
    std::string bridgeHostArg = "127.0.0.1";
    uint16_t bridgePort = rt::usd::kDefaultBridgePort;
    bool parseError = false;
    std::string errorMsg;
};

bool ParseStrictUnsigned(const char* raw, uint64_t& out) {
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    const std::string_view sv(raw);
    for (char c : sv) {
        if (!std::isdigit(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    try {
        size_t pos = 0;
        const unsigned long long val = std::stoull(std::string(sv), &pos, 10);
        if (pos != sv.size()) {
            return false;
        }
        out = static_cast<uint64_t>(val);
        return true;
    } catch (...) {
        return false;
    }
}

void PrintUsage() {
    std::cout
        << "RealityTransformer Studio (OpenGL 4.6 PBR / Compute Path Tracer + World Model)\n"
        << "Usage: RealityTransformer [options]\n"
        << "  --help                 Show this help message and exit\n"
        << "  --verify-only          Run headless Core + OpenGL 4.6 RHI smoke verification\n"
        << "  --headless             Create a hidden GLFW window (no GUI swap)\n"
        << "  --visible              Force a visible window (even with --verify-only)\n"
        << "  --frames <N>           Render N frames (>= 0) and exit cleanly\n"
        << "  --width <W>            Viewport width (default: 1280)\n"
        << "  --height <H>           Viewport height (default: 720)\n"
        << "  --samples <S>          Path-tracer samples per frame (default: 2)\n"
        << "  --scene <name>         cornell | pbr_showcase | worldmodel_live | hal_tejas_live | worldmodel_replay\n"
        << "  --stage <path.usda>    Load an OpenUSD (.usda) stage directly into Viewport\n"
        << "  --mode <mode>          pathtraced | raster | albedo | normal | heatmap\n"
        << "  --onnx <path>          ONNX World Model path (for worldmodel_live / hal_tejas_live)\n"
        << "  --pilot <path>         ONNX Neural Pilot path (for hal_tejas_live)\n"
        << "  --replay <path>        Ghost trajectory JSON path (for worldmodel_replay)\n"
        << "  --regime <r>           nominal | hifi (for worldmodel_live, default: hifi)\n"
        << "  --bridge-host <ip>     Python State Bridge UDP bind host (default: 127.0.0.1; use 0.0.0.0 for WSL2<->Windows)\n"
        << "  --bridge-port <port>   Python State Bridge UDP port (default: 5555)\n"
        << "  --layout-ini <path>    ImGui layout persistence file (default: <exe_dir>/studio_layout.ini)\n"
        << "  --reset-layout         Reset interactive Studio panel layout to defaults\n"
        << "  --screenshot <path>    Export final rendered viewport to PPM\n";
}

CLIOptions ParseCLI(int argc, char** argv) {
    CLIOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            opts.showHelp = true;
        } else if (arg == "--verify-only") {
            opts.verifyOnly = true;
        } else if (arg == "--headless") {
            opts.headless = true;
        } else if (arg == "--visible") {
            opts.forceVisible = true;
        } else if (arg == "--reset-layout") {
            opts.resetLayout = true;
        } else if (arg == "--frames") {
            if (i + 1 >= argc) {
                opts.parseError = true;
                opts.errorMsg = "--frames requires a non-negative integer argument";
                return opts;
            }
            if (!ParseStrictUnsigned(argv[++i], opts.maxFrames)) {
                opts.parseError = true;
                opts.errorMsg = "Invalid non-negative integer for --frames";
                return opts;
            }
        } else if (arg == "--width" || arg == "--height" || arg == "--samples" || arg == "--bridge-port") {
            if (i + 1 >= argc) {
                opts.parseError = true;
                opts.errorMsg = std::string(arg) + " requires a positive integer argument";
                return opts;
            }
            uint64_t v = 0;
            if (!ParseStrictUnsigned(argv[++i], v) || v == 0) {
                opts.parseError = true;
                opts.errorMsg = std::string("Invalid positive integer for ") + std::string(arg);
                return opts;
            }
            if (arg == "--width") {
                opts.width = static_cast<uint32_t>(v);
                opts.widthExplicit = true;
            } else if (arg == "--height") {
                opts.height = static_cast<uint32_t>(v);
                opts.heightExplicit = true;
            } else if (arg == "--bridge-port") {
                if (v > 65535u) {
                    opts.parseError = true;
                    opts.errorMsg = "--bridge-port must be in range 1..65535";
                    return opts;
                }
                opts.bridgePort = static_cast<uint16_t>(v);
            } else {
                opts.samplesPerFrame = static_cast<uint32_t>(v);
            }
        } else if (arg == "--scene" || arg == "--mode" || arg == "--screenshot" ||
                   arg == "--onnx" || arg == "--pilot" || arg == "--replay" || arg == "--regime" ||
                   arg == "--layout-ini" || arg == "--stage" || arg == "--bridge-host") {
            if (i + 1 >= argc) {
                opts.parseError = true;
                opts.errorMsg = std::string(arg) + " requires an argument";
                return opts;
            }
            const std::string val = argv[++i];
            if (arg == "--scene") opts.sceneArg = val;
            else if (arg == "--mode") opts.modeArg = val;
            else if (arg == "--screenshot") opts.screenshotArg = val;
            else if (arg == "--onnx") opts.onnxArg = val;
            else if (arg == "--pilot") opts.pilotArg = val;
            else if (arg == "--replay") opts.replayArg = val;
            else if (arg == "--regime") opts.regimeArg = val;
            else if (arg == "--layout-ini") opts.layoutIniArg = val;
            else if (arg == "--stage") opts.stageArg = val;
            else if (arg == "--bridge-host") opts.bridgeHostArg = val;
        } else {
            opts.parseError = true;
            opts.errorMsg = std::string("Unknown argument: ") + std::string(arg);
            return opts;
        }
    }
    return opts;
}

bool WriteTexturePPMTopDown(const std::filesystem::path& path, GLuint texId, int width, int height) {
    if (texId == 0u || width <= 0 || height <= 0) {
        return false;
    }
    const size_t totalBytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    std::vector<uint8_t> bottomUp(totalBytes, 0u);
    glGetTextureImage(
        texId,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        static_cast<GLsizei>(bottomUp.size()),
        bottomUp.data());

    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        return false;
    }
    out << "P6\n" << width << " " << height << "\n255\n";
    for (int y = height - 1; y >= 0; --y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
            const char rgb[3] = {
                static_cast<char>(bottomUp[idx]),
                static_cast<char>(bottomUp[idx + 1]),
                static_cast<char>(bottomUp[idx + 2])
            };
            out.write(rgb, 3);
        }
    }
    return static_cast<bool>(out);
}

RealityTransformer::RenderMode ParseRenderMode(const std::string& modeStr) {
    using RealityTransformer::RenderMode;
    std::string lower = modeStr;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (lower == "raster" || lower == "rasterpbr" || lower == "pbr") return RenderMode::RasterPBR;
    if (lower == "albedo" || lower == "albedobuffer") return RenderMode::AlbedoBuffer;
    if (lower == "normal" || lower == "normalbuffer") return RenderMode::NormalBuffer;
    if (lower == "heatmap" || lower == "bvhheatmap") return RenderMode::BVHHeatmap;
    return RenderMode::PathTraced;
}

int RunVerifyOnly(const CLIOptions& opts) {
    using namespace RealityTransformer;

    WindowSpec spec;
    spec.title = "RealityTransformer Verify";
    spec.width = 640;
    spec.height = 480;
    spec.visible = opts.forceVisible;
    spec.vsync = false;
    spec.debugContext = true;

    auto window = Window::Create(spec);
    if (!window.has_value() || !window->IsValid()) {
        Logger::Fatal("Verify", "Failed to initialize OpenGL 4.6 window");
        return 1;
    }

    if (!GLAD_GL_VERSION_4_6) {
        Logger::Fatal("Verify", "OpenGL 4.6 Core is not active");
        return 1;
    }

    if (!GLCheck::VerifyCleanGLState("M1_Startup")) {
        return 1;
    }

    static constexpr const char* kVertSrc = R"(#version 460 core
layout(location = 0) in vec3 aPos;
layout(std140, binding = 0) uniform TestUBO {
    vec4 uColor;
};
out vec4 vColor;
void main() {
    vColor = uColor;
    gl_Position = vec4(aPos, 1.0);
}
)";

    static constexpr const char* kFragSrc = R"(#version 460 core
in vec4 vColor;
out vec4 FragColor;
void main() {
    FragColor = vColor;
}
)";

    static constexpr const char* kCompSrc = R"(#version 460 core
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(rgba32f, binding = 0) uniform writeonly image2D uOutImage;
layout(std430, binding = 0) buffer OutBuffer {
    uint values[];
};
void main() {
    imageStore(uOutImage, ivec2(0, 0), vec4(0.25, 0.5, 0.75, 1.0));
    values[0] = 0x12345678u;
}
)";

    std::string shaderErr;
    auto shader = Shader::CreateFromSource(kVertSrc, kFragSrc, "m1_smoke.vert", "m1_smoke.frag", {}, &shaderErr);
    if (!shader.has_value()) {
        Logger::Fatal("Verify", "Graphics shader compile/link failed: " + shaderErr);
        return 1;
    }

    auto compute = ComputeShader::CreateFromSource(kCompSrc, "m1_smoke.comp", {}, &shaderErr);
    if (!compute.has_value()) {
        Logger::Fatal("Verify", "Compute shader compile/link failed: " + shaderErr);
        return 1;
    }

    const std::array<glm::vec3, 3> vertices = {
        glm::vec3(-0.5f, -0.5f, 0.0f),
        glm::vec3( 0.5f, -0.5f, 0.0f),
        glm::vec3( 0.0f,  0.5f, 0.0f)
    };
    const std::array<uint32_t, 3> indices = { 0u, 1u, 2u };

    auto vbo = VertexBuffer::Create<glm::vec3>(vertices);
    auto ebo = IndexBuffer::Create(indices);
    auto vao = VertexArray::Create();
    if (!vbo || !ebo || !vao) {
        Logger::Fatal("Verify", "Failed to create VAO/VBO/EBO");
        return 1;
    }

    const std::array<VertexAttribute, 1> attrs = {
        VertexAttribute{ 0, 3, GL_FLOAT, false, 0 }
    };
    vao->AttachVertexBuffer(0, *vbo, sizeof(glm::vec3), attrs);
    vao->AttachIndexBuffer(*ebo);

    const glm::vec4 testColor(0.2f, 0.6f, 0.9f, 1.0f);
    auto ubo = UBO::Create(sizeof(glm::vec4), &testColor);
    uint32_t initVal = 0u;
    auto ssbo = SSBO::Create(sizeof(uint32_t), &initVal);
    auto imageTex = Texture2D::Create(16, 16, TextureFormat::RGBA32F, TextureFilter::Nearest);
    FramebufferSpec fbSpec;
    fbSpec.width = 64;
    fbSpec.height = 64;
    auto fbo = Framebuffer::Create(fbSpec);

    if (!ubo || !ssbo || !imageTex || !fbo || !fbo->IsComplete()) {
        Logger::Fatal("Verify", "Failed to create UBO/SSBO/Texture2D/Framebuffer");
        return 1;
    }

    ssbo->BindBase(0);
    imageTex->BindImage(0, GL_WRITE_ONLY);
    compute->Dispatch(1, 1, 1);
    ComputeShader::Unbind();

    uint32_t readVal = 0u;
    if (!ssbo->ReadBack(0, sizeof(uint32_t), &readVal) || readVal != 0x12345678u) {
        Logger::Fatal("Verify", "SSBO readback mismatch");
        return 1;
    }

    fbo->Bind();
    glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    ubo->BindBase(0);
    shader->Bind();
    vao->Bind();
    glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(ebo->GetCount()), GL_UNSIGNED_INT, nullptr);
    VertexArray::Unbind();
    Shader::Unbind();
    Framebuffer::Unbind();

    if (!GLCheck::VerifyCleanGLState("M1_RHI_Smoke", { 0u, 0u, true, true })) {
        Logger::Fatal("Verify", "GL state verification failed after M1 smoke test");
        return 1;
    }

    Logger::Info("Verify", "[PASS] RealityTransformer Core + RHI verification succeeded.");
    return 0;
}

class StudioApplication final : public RealityTransformer::Application {
public:
    StudioApplication(RealityTransformer::ApplicationConfig config, CLIOptions cli)
        : Application(std::move(config)), m_CLI(std::move(cli))
    {
    }

protected:
    bool OnInit() override {
        using namespace RealityTransformer;

        m_RenderMode = ParseRenderMode(m_CLI.modeArg);
        m_PTSettings.samplesPerFrame = m_CLI.samplesPerFrame;
        m_PTSettings.enableDenoiser = true;

        std::string sceneLower = m_CLI.sceneArg;
        std::transform(sceneLower.begin(), sceneLower.end(), sceneLower.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });

        bool loaded = false;
        std::string stageLabel = "ViewportStage";
        if (!m_CLI.stageArg.empty()) {
            loaded = m_StageManager.LoadStageFromUsda(m_Scene, m_CLI.stageArg);
            m_PlayingWM = false;
        } else if (sceneLower == "pbr_showcase" || sceneLower == "showcase") {
            loaded = BuiltinScenes::LoadPBRShowcase(m_Scene, BuiltinScenes::ResolveDefaultAssetsRoot());
            stageLabel = "PBRShowcase";
        } else if (sceneLower == "worldmodel_live") {
            const bool hiFi = (m_CLI.regimeArg != "nominal");
            loaded = m_WorldModel.InitLive(m_Scene, m_CLI.onnxArg, hiFi, 2026ULL);
            m_PlayingWM = true;
            stageLabel = "RoverPusher3D (Live)";
        } else if (sceneLower == "hal_tejas_live" || sceneLower == "hal_tejas") {
            const bool hiFi = (m_CLI.regimeArg != "nominal");
            loaded = m_WorldModel.InitHalTejasLive(
                m_Scene,
                ResolveTejasOnnxPath(m_CLI.onnxArg, "hal_tejas_hifi_wm.onnx"),
                ResolveTejasOnnxPath(m_CLI.pilotArg, "hal_tejas_pilot.onnx"),
                hiFi,
                2026ULL);
            m_PlayingWM = true;
            stageLabel = "HAL_Tejas_6DOF (Live)";
        } else if (sceneLower == "worldmodel_replay") {
            loaded = m_WorldModel.InitReplay(m_Scene, m_CLI.replayArg);
            m_PlayingWM = false; // Accumulate clean high-SPP path-traced samples on target frame
            stageLabel = "RoverPusher3D (Replay)";
        } else {
            loaded = BuiltinScenes::LoadCornellBox(m_Scene);
            stageLabel = "CornellBox";
        }

        if (!loaded) {
            Logger::Error("Studio", "Failed to load requested scene/stage");
            return false;
        }

        if (m_CLI.stageArg.empty()) {
            m_StageManager.CaptureStageFromScene(m_Scene, stageLabel);
        }

        const uint32_t initW = (GetWindow().GetWidth() > 0u) ? GetWindow().GetWidth() : m_CLI.width;
        const uint32_t initH = (GetWindow().GetHeight() > 0u) ? GetWindow().GetHeight() : m_CLI.height;
        m_Scene.camera.SetViewportSize(initW, initH);
        m_ViewportRenderer = ViewportRenderer::Create(initW, initH, PathTracer::ResolveDefaultShadersDir());
        if (!m_ViewportRenderer || !m_ViewportRenderer->IsValid()) {
            Logger::Error("Studio", "Failed to create ViewportRenderer");
            return false;
        }

        if (!m_CLI.headless) {
            // Resolve default stages & examples bookmark directories
            std::error_code ec;
            const std::filesystem::path exeDir = std::filesystem::path(m_CLI.layoutIniArg).parent_path();
            m_StagesDir = (std::filesystem::is_directory(exeDir / "stages", ec))
                ? (exeDir / "stages")
                : (BuiltinScenes::ResolveDefaultAssetsRoot() / "stages");
            const std::filesystem::path examplesDir = std::filesystem::is_directory(exeDir / "examples", ec)
                ? (exeDir / "examples")
                : std::filesystem::current_path(ec);
            m_StageFileDialog.SetBookmarks(m_StagesDir, examplesDir, std::filesystem::current_path(ec));

            // Auto-start Python State Bridge listener on configured host:port
            m_StageManager.StartStateBridge(m_CLI.bridgeHostArg, m_CLI.bridgePort);

            StageMenuCallbacks stageCb;
            stageCb.onOpenUsda = [this]() {
                m_StageFileDialog.OpenForLoad(m_StagesDir);
            };
            stageCb.onSaveUsda = [this]() {
                std::string defName = m_StageManager.GetStageLabel();
                if (defName.size() < 5 || defName.substr(defName.size() - 5) != ".usda") {
                    defName = "viewport_stage.usda";
                }
                m_StageFileDialog.OpenForSave(m_StagesDir, defName);
            };
            stageCb.onCaptureFromViewport = [this]() {
                m_StageManager.CaptureStageFromScene(m_Scene, "ViewportStage");
                m_StagePanel.ClearSelection();
            };
            stageCb.onNewEmptyStage = [this]() {
                m_PlayingWM = false;
                m_StageManager.NewEmptyStage(m_Scene);
                m_StagePanel.ClearSelection();
            };
            stageCb.onLoadSampleRoverArena = [this]() {
                LoadUsdaIntoViewport(m_StagesDir / "rover_arena.usda");
            };
            stageCb.onLoadSampleZUpRobotics = [this]() {
                LoadUsdaIntoViewport(m_StagesDir / "zup_robotics_test.usda");
            };
            stageCb.onLoadSampleHalTejasAirbase = [this]() {
                LoadUsdaIntoViewport(m_StagesDir / "hal_tejas_airbase.usda");
            };
            stageCb.onLoadBuiltinHalTejasLive = [this]() {
                const bool hiFi = (m_CLI.regimeArg != "nominal");
                if (m_WorldModel.InitHalTejasLive(
                        m_Scene,
                        ResolveTejasOnnxPath(m_CLI.onnxArg, "hal_tejas_hifi_wm.onnx"),
                        ResolveTejasOnnxPath(m_CLI.pilotArg, "hal_tejas_pilot.onnx"),
                        hiFi,
                        2026ULL)) {
                    m_PlayingWM = true;
                    m_StageManager.CaptureStageFromScene(m_Scene, "HAL_Tejas_6DOF (Live)");
                    m_StagePanel.ClearSelection();
                    m_Scene.camera.SetViewportSize(m_ViewportRenderer->GetWidth(), m_ViewportRenderer->GetHeight());
                }
            };
            stageCb.onLoadBuiltinLiveWM = [this]() {
                const bool hiFi = (m_CLI.regimeArg != "nominal");
                if (m_WorldModel.InitLive(m_Scene, m_CLI.onnxArg, hiFi, 2026ULL)) {
                    m_PlayingWM = true;
                    m_StageManager.CaptureStageFromScene(m_Scene, "RoverPusher3D (Live)");
                    m_StagePanel.ClearSelection();
                    m_Scene.camera.SetViewportSize(m_ViewportRenderer->GetWidth(), m_ViewportRenderer->GetHeight());
                }
            };
            stageCb.onLoadBuiltinCornell = [this]() {
                m_PlayingWM = false;
                if (BuiltinScenes::LoadCornellBox(m_Scene)) {
                    m_StageManager.CaptureStageFromScene(m_Scene, "CornellBox");
                    m_StagePanel.ClearSelection();
                    m_Scene.camera.SetViewportSize(m_ViewportRenderer->GetWidth(), m_ViewportRenderer->GetHeight());
                }
            };
            stageCb.isStateBridgeRunning = [this]() {
                return m_StageManager.GetBridgeStatus().running;
            };
            stageCb.getStateBridgeEndpoint = [this]() {
                const auto& st = m_StageManager.GetBridgeStatus();
                return st.bindHost + ":" + std::to_string(st.port);
            };
            stageCb.onToggleStateBridge = [this](bool enable) {
                if (enable) {
                    m_StageManager.StartStateBridge(m_CLI.bridgeHostArg, m_CLI.bridgePort);
                } else {
                    m_StageManager.StopStateBridge();
                }
            };

            if (!m_CLI.layoutIniArg.empty()) {
                m_ImGui.SetIniFilePath(m_CLI.layoutIniArg);
            }
            m_ImGui.EnableDefaultStudioLayout(true);
            m_ImGui.SetExitCallback([this]() { RequestExit(); });
            m_ImGui.SetStageMenuCallbacks(std::move(stageCb));
            if (m_CLI.resetLayout) {
                m_ImGui.RequestResetLayout();
            }
            if (!m_ImGui.Init(GetWindow().GetNativeWindow())) {
                Logger::Error("Studio", "Failed to initialize ImGuiLayer");
                return false;
            }
        }

        return GLCheck::VerifyCleanGLState("Studio_OnInit", { 0u, 0u, true, true });
    }

    void OnUpdate(float deltaTime) override {
        using namespace RealityTransformer;

        m_ElapsedWallSec += static_cast<double>(deltaTime);
        m_LastFrameMs = deltaTime * 1000.0f;
        m_LastFPS = (deltaTime > 1e-6f) ? (1.0f / deltaTime) : 0.0f;

        if (Input::IsKeyDown(GLFW_KEY_ESCAPE) && !m_StageFileDialog.IsOpen()) {
            RequestExit();
            return;
        }

        if (!m_CLI.headless && !m_StageFileDialog.IsOpen()) {
            Input::SetViewportHovered(m_ViewportPanel.IsHovered());
            Input::SetViewportFocused(m_ViewportPanel.IsFocused());

            const bool isTejasLive =
                !m_StageManager.IsExternalUsdaActive() &&
                m_WorldModel.GetMode() == WorldModelMode::LiveSimulation &&
                m_WorldModel.GetSceneKind() == WorldModelSceneKind::HalTejasFlight3D;

            // Hotkey L toggles Command Landing / Go-Around in HAL Tejas Live mode
            const bool typingText = (ImGui::GetCurrentContext() != nullptr) && ImGui::GetIO().WantTextInput;
            const bool lDown = !typingText && Input::IsKeyDown(GLFW_KEY_L);
            if (isTejasLive && lDown && !m_PrevLandingHotkeyDown) {
                m_WorldModel.SetLandingCommand(!m_WorldModel.IsLandingCommanded());
            }
            m_PrevLandingHotkeyDown = lDown;

            if (isTejasLive && m_WorldModel.IsManualControl() && !typingText) {
                const float pitch = (Input::IsKeyDown(GLFW_KEY_S) ? 1.0f : 0.0f) - (Input::IsKeyDown(GLFW_KEY_W) ? 1.0f : 0.0f);
                const float roll = (Input::IsKeyDown(GLFW_KEY_D) ? 1.0f : 0.0f) - (Input::IsKeyDown(GLFW_KEY_A) ? 1.0f : 0.0f);
                const float yaw = (Input::IsKeyDown(GLFW_KEY_E) ? 1.0f : 0.0f) - (Input::IsKeyDown(GLFW_KEY_Q) ? 1.0f : 0.0f);
                const float thrDelta = ((Input::IsKeyDown(GLFW_KEY_LEFT_SHIFT) ? 1.0f : 0.0f) -
                                        (Input::IsKeyDown(GLFW_KEY_LEFT_CONTROL) ? 1.0f : 0.0f)) * deltaTime * 0.8f;
                m_WorldModel.SetManualFlightInputs(thrDelta, pitch, roll, yaw);
            } else if ((!isTejasLive || m_WorldModel.GetFlightCameraMode() == FlightCameraMode::FreeFly) &&
                       (m_ViewportPanel.IsHovered() || m_ViewportPanel.IsFocused() || Input::IsCursorCaptured())) {
                m_Scene.camera.UpdateFromInput(deltaTime, true);
            }
        }

        if (m_PlayingWM && !m_StageManager.IsExternalUsdaActive() &&
            m_WorldModel.GetMode() == WorldModelMode::LiveSimulation) {
            m_WorldModel.StepLive(m_Scene);
            m_StageManager.SyncLiveTransformsFromScene(m_Scene);
        }

        if (!m_StageManager.IsExternalUsdaActive() &&
            m_WorldModel.GetMode() == WorldModelMode::LiveSimulation &&
            m_WorldModel.GetSceneKind() == WorldModelSceneKind::HalTejasFlight3D) {
            m_WorldModel.UpdateFlightCamera(m_Scene, deltaTime);
        }

        if (!m_CLI.headless) {
            m_StageManager.PollStateBridge(m_Scene, m_ElapsedWallSec);
        }
    }

    void OnRender() override {
        using namespace RealityTransformer;

        if (!m_ViewportRenderer) {
            return;
        }

        if (m_CLI.headless) {
            m_ViewportRenderer->Render(m_Scene, m_RenderMode, m_PTSettings);
            return;
        }

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glClearColor(0.06f, 0.07f, 0.09f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        m_ImGui.BeginFrame();
        m_ImGui.BeginDockSpace();

        m_ControlsPanel.OnImGuiRender(m_RenderMode, m_PTSettings);
        m_MaterialPanel.OnImGuiRender(m_Scene);
        m_TelemetryPanel.OnImGuiRender(m_ViewportRenderer->GetPathTracerStats(), m_LastFrameMs, m_LastFPS);
        m_WorldModelPanel.OnImGuiRender(m_WorldModel, m_Scene, m_PlayingWM);

        PoseDriveOwner driveOwner = PoseDriveOwner::User;
        if (m_StageManager.GetBridgeStatus().activeStream) {
            driveOwner = PoseDriveOwner::PythonStateBridge;
        } else if (m_PlayingWM && !m_StageManager.IsExternalUsdaActive() &&
                   m_WorldModel.GetMode() == WorldModelMode::LiveSimulation) {
            driveOwner = PoseDriveOwner::JoltSimulation;
        }
        m_StagePanel.OnImGuiRender(m_StageManager, m_Scene, driveOwner, [this](int32_t matIdx) {
            m_MaterialPanel.SetSelectedMaterialIndex(matIdx);
            ImGui::SetWindowFocus("Material Editor");
        });

        std::filesystem::path chosenPath;
        StageDialogMode completedMode = StageDialogMode::None;
        if (m_StageFileDialog.OnImGuiRender(chosenPath, completedMode)) {
            if (completedMode == StageDialogMode::OpenUsda) {
                LoadUsdaIntoViewport(chosenPath);
            } else if (completedMode == StageDialogMode::SaveUsda) {
                m_StageManager.SaveStageToUsda(m_Scene, chosenPath);
            }
        }

        m_ViewportPanel.OnImGuiRender(m_ViewportRenderer->GetDisplayTextureID());
        const uint32_t vpW = m_ViewportPanel.GetWidth();
        const uint32_t vpH = m_ViewportPanel.GetHeight();
        if (vpW > 0u && vpH > 0u) {
            m_ViewportRenderer->Resize(vpW, vpH);
            m_Scene.camera.SetViewportSize(vpW, vpH);
        }

        m_ViewportRenderer->Render(m_Scene, m_RenderMode, m_PTSettings);

        m_ImGui.EndDockSpace();
        m_ImGui.EndFrame();
    }

    void OnShutdown() override {
        using namespace RealityTransformer;

        m_StageManager.StopStateBridge();

        if (!m_CLI.screenshotArg.empty() && m_ViewportRenderer && m_ViewportRenderer->IsValid()) {
            const uint32_t texId = m_ViewportRenderer->GetDisplayTextureID();
            const int w = static_cast<int>(m_ViewportRenderer->GetWidth());
            const int h = static_cast<int>(m_ViewportRenderer->GetHeight());
            if (WriteTexturePPMTopDown(m_CLI.screenshotArg, texId, w, h)) {
                Logger::Info("Studio", "Exported screenshot: " + m_CLI.screenshotArg);
            } else {
                Logger::Error("Studio", "Failed to export screenshot: " + m_CLI.screenshotArg);
            }
        }

        m_ImGui.Shutdown();
        m_ViewportRenderer.reset();
        m_Scene.Clear();
        GLCheck::VerifyCleanGLState("Studio_OnShutdown", { 0u, 0u, true, true });
    }

private:
    std::filesystem::path ResolveTejasOnnxPath(const std::string& explicitArg, const std::string& defaultName) const {
        std::error_code ec;
        if (!explicitArg.empty() && std::filesystem::exists(explicitArg, ec)) {
            // Avoid accidentally feeding a RoverPusher3D model into HAL Tejas when switching from Stage menu
            const std::string fname = std::filesystem::path(explicitArg).filename().string();
            if (fname.find("tejas") != std::string::npos || fname.find("Tejas") != std::string::npos) {
                return explicitArg;
            }
        }
        const std::filesystem::path exeDir = std::filesystem::path(m_CLI.layoutIniArg).parent_path();
        const std::array<std::filesystem::path, 3> candidates = {
            exeDir / "examples" / defaultName,
            std::filesystem::current_path(ec) / "build" / "bin" / "examples" / defaultName,
            std::filesystem::current_path(ec) / "runs" / "hal_tejas" / defaultName
        };
        for (const auto& c : candidates) {
            if (!c.empty() && std::filesystem::exists(c, ec)) {
                return c;
            }
        }
        return {};
    }

    void LoadUsdaIntoViewport(const std::filesystem::path& path) {
        m_PlayingWM = false;
        if (m_StageManager.LoadStageFromUsda(m_Scene, path)) {
            m_StagePanel.ClearSelection();
            if (m_ViewportRenderer) {
                m_Scene.camera.SetViewportSize(m_ViewportRenderer->GetWidth(), m_ViewportRenderer->GetHeight());
            }
        }
    }

    CLIOptions m_CLI;
    RealityTransformer::Scene m_Scene;
    RealityTransformer::WorldModelBridge m_WorldModel;
    RealityTransformer::StageManager m_StageManager;
    std::optional<RealityTransformer::ViewportRenderer> m_ViewportRenderer;

    RealityTransformer::ImGuiLayer m_ImGui;
    RealityTransformer::ViewportPanel m_ViewportPanel;
    RealityTransformer::ControlsPanel m_ControlsPanel;
    RealityTransformer::MaterialEditorPanel m_MaterialPanel;
    RealityTransformer::TelemetryPanel m_TelemetryPanel;
    RealityTransformer::WorldModelPanel m_WorldModelPanel;
    RealityTransformer::StagePanel m_StagePanel;
    RealityTransformer::StageFileDialog m_StageFileDialog;
    std::filesystem::path m_StagesDir;

    RealityTransformer::RenderMode m_RenderMode = RealityTransformer::RenderMode::PathTraced;
    RealityTransformer::PathTracerSettings m_PTSettings{};
    bool m_PlayingWM = false;
    bool m_PrevLandingHotkeyDown = false;
    double m_ElapsedWallSec = 0.0;
    float m_LastFrameMs = 16.67f;
    float m_LastFPS = 60.0f;
};

} // namespace

int main(int argc, char** argv) {
    CLIOptions opts = ParseCLI(argc, argv);
    if (opts.parseError) {
        std::cerr << "Error: " << opts.errorMsg << "\n\n";
        PrintUsage();
        return 1;
    }
    if (opts.showHelp) {
        PrintUsage();
        return 0;
    }
    if (opts.verifyOnly) {
        return RunVerifyOnly(opts);
    }

    if (!opts.headless && opts.layoutIniArg.empty()) {
        std::error_code ec;
        std::filesystem::path exePath = (argc > 0 && argv[0] != nullptr)
            ? std::filesystem::weakly_canonical(std::filesystem::path(argv[0]), ec)
            : std::filesystem::path{};
        if (!ec && exePath.has_parent_path()) {
            opts.layoutIniArg = (exePath.parent_path() / "studio_layout.ini").string();
        } else {
            opts.layoutIniArg = "studio_layout.ini";
        }
    }

    RealityTransformer::ApplicationConfig config;
    config.window.title = "";
    const bool interactiveDefaultSize = !opts.headless && !opts.widthExplicit && !opts.heightExplicit;
    config.window.width = interactiveDefaultSize ? 1600u : opts.width;
    config.window.height = interactiveDefaultSize ? 900u : opts.height;
    config.window.maximized = interactiveDefaultSize;
    config.window.visible = opts.forceVisible || !opts.headless;
    config.window.vsync = !opts.headless;
    config.window.debugContext = true;
    config.maxFrames = opts.maxFrames;

    StudioApplication app(std::move(config), opts);
    return app.Run();
}
