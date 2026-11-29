// Pairwise Tier 3 C++ Interface Contract Tests — M1 + M2 (P04, P05, P07, P08, P09, P10, P12)
// Built iff RealityTransformerCore, RealityTransformerRHI, and RealityTransformerScene exist.

#include "e2e_gl_helpers.hpp"

#include "core/Input.h"
#include "core/Logger.h"
#include "core/Window.h"
#include "rhi/GLCheck.h"
#include "rhi/Shader.h"
#include "scene/BuiltinScenes.h"
#include "scene/Camera.h"
#include "scene/ModelLoader.h"
#include "scene/Scene.h"
#include "scene/SceneSerializer.h"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace fs = std::filesystem;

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

std::optional<Window> CreateHiddenGL46Window(const char* title) {
    WindowSpec spec{};
    spec.title = title;
    spec.width = 320;
    spec.height = 240;
    spec.visible = false;
    spec.debugContext = true;
    return Window::Create(spec);
}

bool MatricesNear(const glm::mat4& a, const glm::mat4& b, float eps = 1e-4f) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            if (!std::isfinite(a[c][r]) || !std::isfinite(b[c][r])) {
                return false;
            }
            if (std::abs(a[c][r] - b[c][r]) > eps) {
                return false;
            }
        }
    }
    return true;
}

bool Vec3Near(const glm::vec3& a, const glm::vec3& b, float eps = 1e-4f) {
    return std::abs(a.x - b.x) <= eps &&
           std::abs(a.y - b.y) <= eps &&
           std::abs(a.z - b.z) <= eps;
}

fs::path ResolveAssetsDir() {
    fs::path p = BuiltinScenes::ResolveDefaultAssetsRoot();
    if (fs::exists(p / "models")) {
        return p;
    }
#ifdef REALITY_ASSETS_DIR
    fs::path defAssets(REALITY_ASSETS_DIR);
    if (fs::exists(defAssets / "models")) {
        return defAssets;
    }
#endif
    return p;
}

bool ContainsDelimitedLineNumber(const std::string& log, const std::string& fileName, int lineNum) {
    if (log.find(fileName) == std::string::npos) {
        return false;
    }
    const std::string n = std::to_string(lineNum);
    return log.find(":" + n) != std::string::npos ||
           log.find("(" + n + ")") != std::string::npos ||
           log.find("line " + n) != std::string::npos ||
           log.find("Line " + n) != std::string::npos;
}

// P04 (F3 + F4): Built binary/Window creates GL 4.6 Core context and destroys cleanly
int Run_P04() {
    auto win = CreateHiddenGL46Window("E2E_PW_P04");
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    if (!GLAD_GL_VERSION_4_6) {
        std::cerr << "GLAD_GL_VERSION_4_6 is false\n";
        return 1;
    }
    GLint major = 0;
    GLint minor = 0;
    GLint profile = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);
    glGetIntegerv(GL_CONTEXT_PROFILE_MASK, &profile);

    if (major < 4 || (major == 4 && minor < 6)) {
        std::cerr << "GL version < 4.6: " << major << "." << minor << "\n";
        return 1;
    }
    if ((profile & GL_CONTEXT_CORE_PROFILE_BIT) == 0) {
        std::cerr << "GL context is not Core profile (mask=" << profile << ")\n";
        return 1;
    }

    win->PollEvents();
    win->SwapBuffers();
    if (!GLCheck::VerifyCleanGLState("P04", {0u, 0u, true, true})) {
        return 1;
    }
    return 0;
}

// P05 (F4 + F5): Window + GLCheck + ShaderPreprocessor catch injected #include error with filename/line in Logger
int Run_P05() {
    auto win = CreateHiddenGL46Window("E2E_PW_P05");
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    std::mutex logMutex;
    std::vector<std::string> capturedLogs;
    Logger::SetMinLevel(LogLevel::Trace);
    const uint64_t sinkId = Logger::AddSink([&](LogLevel /*level*/, std::string_view line) {
        std::lock_guard<std::mutex> lock(logMutex);
        capturedLogs.emplace_back(line);
    });

    const fs::path tmpDir = fs::temp_directory_path() / "rt_e2e_pw_p05";
    std::error_code ec;
    fs::remove_all(tmpDir, ec);
    fs::create_directories(tmpDir, ec);

    const fs::path incPath = tmpDir / "injected_err.glsl";
    const fs::path vertPath = tmpDir / "ok.vert";
    const fs::path fragPath = tmpDir / "entry.frag";

    {
        std::ofstream fInc(incPath);
        fInc << "float okFuncA() { return 1.0; }\n"
             << "float okFuncB() { return 2.0; }\n"
             << "invalid_glsl_token_p05;\n";
    }
    {
        std::ofstream fVert(vertPath);
        fVert << "#version 460 core\nvoid main() { gl_Position = vec4(0.0); }\n";
    }
    {
        std::ofstream fFrag(fragPath);
        fFrag << "#version 460 core\n#include \"injected_err.glsl\"\nout vec4 FragColor;\n"
              << "void main() { FragColor = vec4(1.0); }\n";
    }

    std::string errLog;
    auto sh = Shader::CreateFromFiles(vertPath, fragPath, {}, &errLog);

    Logger::RemoveSink(sinkId);
    fs::remove_all(tmpDir, ec);

    if (sh && sh->IsValid()) {
        std::cerr << "Malformed included shader unexpectedly compiled\n";
        return 1;
    }
    if (!ContainsDelimitedLineNumber(errLog, "injected_err.glsl", 3)) {
        std::cerr << "errLog missing injected_err.glsl:3 -> " << errLog << "\n";
        return 1;
    }

    bool loggerMatched = false;
    {
        std::lock_guard<std::mutex> lock(logMutex);
        for (const auto& line : capturedLogs) {
            if (ContainsDelimitedLineNumber(line, "injected_err.glsl", 3)) {
                loggerMatched = true;
                break;
            }
        }
    }
    if (!loggerMatched) {
        std::cerr << "Logger sink did not capture injected_err.glsl line 3 error\n";
        return 1;
    }

    return GLCheck::VerifyCleanGLState("P05", {0u, 0u, true, true}) ? 0 : 1;
}

// P07 (F6 + F7): Scene hierarchy update + Camera::UpdateFromInput maintains consistent matrices and dirty flag
int Run_P07() {
    auto win = CreateHiddenGL46Window("E2E_PW_P07");
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    Input::Init(win->GetNativeWindow());

    Scene scene;
    const uint32_t rootIdx = scene.CreateEntity("Root");
    const uint32_t childIdx = scene.CreateEntity("Child");
    const uint32_t grandIdx = scene.CreateEntity("Grandchild");

    scene.entities[rootIdx].transform.SetPosition({1.0f, 2.0f, -1.0f});
    scene.entities[rootIdx].transform.SetEulerDegrees({0.0f, 90.0f, 0.0f});
    scene.entities[rootIdx].transform.SetScale({2.0f, 2.0f, 2.0f});

    scene.entities[childIdx].transform.SetPosition({1.0f, 0.0f, 0.0f});
    scene.entities[childIdx].transform.SetScale({0.5f, 1.0f, 1.0f});

    scene.entities[grandIdx].transform.SetPosition({0.0f, 3.0f, 0.0f});
    scene.entities[grandIdx].transform.SetScale({1.0f, 0.5f, 2.0f});

    if (!scene.SetEntityParent(childIdx, static_cast<int32_t>(rootIdx)) ||
        !scene.SetEntityParent(grandIdx, static_cast<int32_t>(childIdx))) {
        std::cerr << "SetEntityParent failed\n";
        Input::Shutdown();
        return 1;
    }

    scene.UpdateTransforms();
    const glm::mat4 expectedWorld =
        scene.entities[rootIdx].transform.GetLocalMatrix() *
        scene.entities[childIdx].transform.GetLocalMatrix() *
        scene.entities[grandIdx].transform.GetLocalMatrix();

    if (!MatricesNear(scene.entities[grandIdx].transform.GetWorldMatrix(), expectedWorld, 1e-4f)) {
        std::cerr << "3-level hierarchy world matrix mismatch\n";
        Input::Shutdown();
        return 1;
    }

    scene.camera.SetViewportSize(800, 600);
    scene.camera.SetPosition({0.0f, 1.5f, 5.0f});
    scene.camera.SetYawPitch(-90.0f, -10.0f);
    scene.camera.ConsumeDirtyFlag();

    Input::BeginFrame();
    Input::SetViewportFocused(true);
    Input::SetViewportHovered(true);
    Input::OnKeyEvent(GLFW_KEY_W, GLFW_PRESS);
    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_PRESS);
    scene.camera.UpdateFromInput(0.016f, true);

    Input::BeginFrame();
    Input::OnCursorPosEvent(0.0, 0.0);  // establish baseline after firstMouse capture
    Input::OnCursorPosEvent(25.0, -15.0);
    const bool moved = scene.camera.UpdateFromInput(0.1f, true);

    Input::OnKeyEvent(GLFW_KEY_W, GLFW_RELEASE);
    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_RELEASE);
    Input::Shutdown();

    if (!moved) {
        std::cerr << "Camera::UpdateFromInput did not report movement/rotation\n";
        return 1;
    }
    if (!scene.camera.ConsumeDirtyFlag() || scene.camera.IsDirty()) {
        std::cerr << "Camera::ConsumeDirtyFlag semantics failed\n";
        return 1;
    }

    const glm::mat4 id(1.0f);
    if (!MatricesNear(scene.camera.GetInvView() * scene.camera.GetView(), id, 1e-4f) ||
        !MatricesNear(scene.camera.GetInvProjection() * scene.camera.GetProjection(), id, 1e-4f)) {
        std::cerr << "Camera inverse view/projection matrices inconsistent\n";
        return 1;
    }

    scene.UpdateTransforms();
    if (!MatricesNear(scene.entities[grandIdx].transform.GetWorldMatrix(), expectedWorld, 1e-4f)) {
        std::cerr << "Hierarchy world matrix drifted after camera update\n";
        return 1;
    }

    return GLCheck::VerifyCleanGLState("P07", {0u, 0u, true, true}) ? 0 : 1;
}

// P08 (F4 + F7): Input simulation drives Camera fly-look and triggers Camera::IsDirty()
int Run_P08() {
    auto win = CreateHiddenGL46Window("E2E_PW_P08");
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }
    Input::Init(win->GetNativeWindow());

    Camera cam;
    cam.SetViewportSize(1280, 720);
    cam.SetPosition({0.0f, 1.0f, 4.0f});
    cam.SetYawPitch(-90.0f, 0.0f);
    cam.SetFovDegrees(45.0f);
    cam.ConsumeDirtyFlag();

    // 1. Keyboard W + E movement
    Input::BeginFrame();
    Input::SetViewportFocused(true);
    Input::SetViewportHovered(true);
    Input::OnKeyEvent(GLFW_KEY_W, GLFW_PRESS);
    Input::OnKeyEvent(GLFW_KEY_E, GLFW_PRESS);
    if (!cam.UpdateFromInput(0.25f, true) || !cam.IsDirty()) {
        std::cerr << "W+E movement did not update camera or mark dirty\n";
        Input::Shutdown();
        return 1;
    }
    if (!(cam.GetPosition().z < 4.0f && cam.GetPosition().y > 1.0f)) {
        std::cerr << "Unexpected W+E movement direction\n";
        Input::Shutdown();
        return 1;
    }
    cam.ConsumeDirtyFlag();
    Input::OnKeyEvent(GLFW_KEY_W, GLFW_RELEASE);
    Input::OnKeyEvent(GLFW_KEY_E, GLFW_RELEASE);

    // 2. RMB fly-look + pitch clamp [-89, 89]
    Input::BeginFrame();
    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_PRESS);
    cam.UpdateFromInput(0.016f, true);  // captures cursor (sets firstMouse = true)

    Input::BeginFrame();
    Input::OnCursorPosEvent(0.0, 0.0);       // baseline mouse position after capture
    Input::OnCursorPosEvent(80.0, -5000.0);  // large upward drag to test pitch clamp
    if (!cam.UpdateFromInput(0.016f, true) || !cam.IsDirty()) {
        std::cerr << "Mouse look did not update camera or mark dirty\n";
        Input::Shutdown();
        return 1;
    }
    if (cam.GetYawDegrees() <= -90.0f || cam.GetPitchDegrees() > 89.0f || cam.GetPitchDegrees() < 88.5f) {
        std::cerr << "Yaw/pitch clamp check failed: yaw=" << cam.GetYawDegrees()
                  << " pitch=" << cam.GetPitchDegrees() << "\n";
        Input::Shutdown();
        return 1;
    }
    cam.ConsumeDirtyFlag();
    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_RELEASE);
    cam.UpdateFromInput(0.016f, true);

    // 3. Scroll FOV zoom
    Input::BeginFrame();
    Input::OnScrollEvent(0.0, 2.5);
    if (!cam.UpdateFromInput(0.016f, true) || !cam.IsDirty()) {
        std::cerr << "Scroll zoom did not update FOV or mark dirty\n";
        Input::Shutdown();
        return 1;
    }
    if (cam.GetFovDegrees() >= 45.0f) {
        std::cerr << "Scroll zoom did not decrease FOV: " << cam.GetFovDegrees() << "\n";
        Input::Shutdown();
        return 1;
    }

    Input::Shutdown();
    return GLCheck::VerifyCleanGLState("P08", {0u, 0u, true, true}) ? 0 : 1;
}

// P09 (F6 + F8): Multi-entity Transform propagates to Mesh bounds and Material bindings
int Run_P09() {
    auto win = CreateHiddenGL46Window("E2E_PW_P09");
    if (!win || !win->IsValid()) {
        std::cerr << "Window::Create failed\n";
        return 1;
    }

    Scene scene;
    Material matA;
    matA.name = "MatA";
    matA.albedo = glm::vec3(0.9f, 0.2f, 0.1f);
    matA.metallic = 1.0f;
    const uint32_t matAIdx = scene.AddMaterial(matA);

    Material matB;
    matB.name = "MatB";
    matB.albedo = glm::vec3(0.1f, 0.8f, 0.3f);
    matB.roughness = 0.25f;
    const uint32_t matBIdx = scene.AddMaterial(matB);

    Mesh quadMesh;
    quadMesh.name = "Quad";
    quadMesh.defaultMaterialIndex = static_cast<int32_t>(matAIdx);
    quadMesh.vertices = {
        Vertex{{-1.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}},
        Vertex{{ 1.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f}},
        Vertex{{ 1.0f,  1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 1.0f}},
        Vertex{{-1.0f,  1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f}},
    };
    quadMesh.indices = {0u, 1u, 2u, 0u, 2u, 3u};
    quadMesh.ComputeBounds();
    const uint32_t quadIdx = scene.AddMesh(std::move(quadMesh));

    const uint32_t sphereIdx = scene.AddMesh(Mesh::CreateUVSphere(0.5f, 12u, 16u, "Sphere"));

    const uint32_t parentEnt = scene.CreateEntity("Parent", static_cast<int32_t>(quadIdx), static_cast<int32_t>(matAIdx));
    const uint32_t childEnt = scene.CreateEntity("Child", static_cast<int32_t>(sphereIdx), static_cast<int32_t>(matBIdx));

    scene.entities[parentEnt].transform.SetPosition({2.0f, 1.0f, -3.0f});
    scene.entities[parentEnt].transform.SetEulerDegrees({0.0f, 45.0f, 0.0f});
    scene.entities[parentEnt].transform.SetScale({2.0f, 0.5f, 1.5f});

    scene.entities[childEnt].transform.SetPosition({1.0f, 0.0f, 0.0f});
    scene.entities[childEnt].transform.SetScale({0.5f, 2.0f, 1.0f});
    if (!scene.SetEntityParent(childEnt, static_cast<int32_t>(parentEnt))) {
        std::cerr << "SetEntityParent failed\n";
        return 1;
    }

    scene.UpdateTransforms();

    for (Mesh& mesh : scene.meshes) {
        if (!mesh.EnsureGPUUploaded() || !mesh.IsUploaded() || mesh.GetVAO() == nullptr || mesh.GetIndexCount() == 0u) {
            std::cerr << "Mesh GPU upload failed for " << mesh.name << "\n";
            return 1;
        }
    }

    if (scene.entities[parentEnt].materialIndex != static_cast<int32_t>(matAIdx) ||
        scene.entities[childEnt].materialIndex != static_cast<int32_t>(matBIdx)) {
        std::cerr << "Material binding mismatch\n";
        return 1;
    }

    auto transformAABB = [](const AABB& local, const glm::mat4& m) {
        AABB world;
        for (int ix = 0; ix < 2; ++ix) {
            for (int iy = 0; iy < 2; ++iy) {
                for (int iz = 0; iz < 2; ++iz) {
                    const glm::vec3 c(
                        ix ? local.max.x : local.min.x,
                        iy ? local.max.y : local.min.y,
                        iz ? local.max.z : local.min.z);
                    world.Expand(glm::vec3(m * glm::vec4(c, 1.0f)));
                }
            }
        }
        return world;
    };

    for (const Entity& ent : scene.entities) {
        const Mesh& mesh = scene.meshes[static_cast<size_t>(ent.meshIndex)];
        const glm::mat4& worldMat = ent.transform.GetWorldMatrix();
        const AABB worldBox = transformAABB(mesh.localBounds, worldMat);
        for (const Vertex& v : mesh.vertices) {
            const glm::vec3 wp = glm::vec3(worldMat * glm::vec4(v.position, 1.0f));
            if (wp.x < worldBox.min.x - 1e-4f || wp.x > worldBox.max.x + 1e-4f ||
                wp.y < worldBox.min.y - 1e-4f || wp.y > worldBox.max.y + 1e-4f ||
                wp.z < worldBox.min.z - 1e-4f || wp.z > worldBox.max.z + 1e-4f) {
                std::cerr << "Transformed vertex escaped world AABB on " << ent.name << "\n";
                return 1;
            }
        }
    }

    return GLCheck::VerifyCleanGLState("P09", {0u, 0u, true, true}) ? 0 : 1;
}

// P10 (F6 + F9): SceneSerializer JSON round-trip preserves entity transforms and parent-child relations
int Run_P10() {
    Scene src;
    if (!BuiltinScenes::LoadCornellBox(src)) {
        std::cerr << "LoadCornellBox failed\n";
        return 1;
    }

    const uint32_t subParent = src.CreateEntity("SubParent", 0, 0);
    const uint32_t subChild = src.CreateEntity("SubChild", 1, 1);
    src.entities[subParent].transform.SetPosition({0.2f, 0.4f, -0.3f});
    src.entities[subParent].transform.SetEulerDegrees({15.0f, 30.0f, -10.0f});
    src.entities[subParent].transform.SetScale({1.2f, 0.8f, 1.5f});

    src.entities[subChild].transform.SetPosition({0.5f, -0.1f, 0.2f});
    src.entities[subChild].transform.SetEulerDegrees({-20.0f, 45.0f, 5.0f});
    src.entities[subChild].transform.SetScale({0.5f, 1.5f, 0.75f});

    if (!src.SetEntityParent(subChild, static_cast<int32_t>(subParent))) {
        std::cerr << "SetEntityParent failed\n";
        return 1;
    }
    src.UpdateTransforms();

    const fs::path tmpJson = fs::temp_directory_path() / "rt_e2e_pw_p10_scene.json";
    std::error_code ec;
    fs::remove(tmpJson, ec);

    const SerializeResult saveRes = SceneSerializer::SaveToFile(src, tmpJson);
    if (!saveRes.success) {
        std::cerr << "SaveToFile failed: " << saveRes.error << "\n";
        return 1;
    }

    Scene loaded;
    const SerializeResult loadRes = SceneSerializer::LoadFromFile(loaded, tmpJson);
    fs::remove(tmpJson, ec);
    if (!loadRes.success) {
        std::cerr << "LoadFromFile failed: " << loadRes.error << "\n";
        return 1;
    }
    loaded.UpdateTransforms();

    if (loaded.entities.size() != src.entities.size() ||
        loaded.materials.size() != src.materials.size() ||
        loaded.meshes.size() != src.meshes.size()) {
        std::cerr << "Round-trip entity/material/mesh count mismatch\n";
        return 1;
    }

    for (size_t i = 0; i < src.entities.size(); ++i) {
        const Entity& a = src.entities[i];
        const Entity& b = loaded.entities[i];
        if (a.name != b.name ||
            a.parentIndex != b.parentIndex ||
            a.children != b.children ||
            a.meshIndex != b.meshIndex ||
            a.materialIndex != b.materialIndex ||
            a.visible != b.visible) {
            std::cerr << "Entity metadata/hierarchy mismatch at index " << i << "\n";
            return 1;
        }
        if (!MatricesNear(a.transform.GetWorldMatrix(), b.transform.GetWorldMatrix(), 1e-4f)) {
            std::cerr << "World matrix mismatch at entity " << a.name << "\n";
            return 1;
        }
    }

    if (!Vec3Near(src.camera.GetPosition(), loaded.camera.GetPosition(), 1e-4f) ||
        std::abs(src.camera.GetYawDegrees() - loaded.camera.GetYawDegrees()) > 1e-4f ||
        std::abs(src.camera.GetPitchDegrees() - loaded.camera.GetPitchDegrees()) > 1e-4f ||
        std::abs(src.camera.GetFovDegrees() - loaded.camera.GetFovDegrees()) > 1e-4f ||
        src.environment.type != loaded.environment.type) {
        std::cerr << "Camera or environment mismatch after JSON round-trip\n";
        return 1;
    }

    return 0;
}

// P12 (F9 + F10): ModelLoader loads PBR Showcase .obj/.mtl with zero missing materials
int Run_P12() {
    const fs::path assetsRoot = ResolveAssetsDir();
    const fs::path modelsDir = assetsRoot / "models";
    const std::array<const char*, 5> objNames = {
        "showcase_pedestal.obj",
        "showcase_torus.obj",
        "showcase_chalice.obj",
        "showcase_gear.obj",
        "showcase_lights.obj",
    };

    for (const char* name : objNames) {
        Scene s;
        const ModelLoadResult res = ModelLoader::LoadObj(s, modelsDir / name);
        if (!res.success || s.entities.empty() || s.materials.empty()) {
            std::cerr << "Failed to load " << name << ": " << res.error << "\n";
            return 1;
        }
    }

    Scene showcase;
    if (!BuiltinScenes::LoadPBRShowcase(showcase, assetsRoot)) {
        std::cerr << "BuiltinScenes::LoadPBRShowcase failed\n";
        return 1;
    }

    if (showcase.entities.empty() || showcase.meshes.empty() || showcase.materials.empty()) {
        std::cerr << "LoadPBRShowcase yielded empty entities/meshes/materials\n";
        return 1;
    }

    size_t meshBearingEntities = 0;
    for (const Entity& ent : showcase.entities) {
        if (ent.meshIndex == Entity::kInvalidIndex) {
            if (ent.children.empty()) {
                std::cerr << "Container entity '" << ent.name << "' has no mesh and no children\n";
                return 1;
            }
            continue;
        }
        ++meshBearingEntities;
        if (ent.meshIndex < 0 || static_cast<size_t>(ent.meshIndex) >= showcase.meshes.size() ||
            ent.materialIndex < 0 || static_cast<size_t>(ent.materialIndex) >= showcase.materials.size()) {
            std::cerr << "Entity '" << ent.name << "' has invalid mesh/material index\n";
            return 1;
        }
    }
    if (meshBearingEntities == 0) {
        std::cerr << "PBR Showcase contains zero mesh-bearing entities\n";
        return 1;
    }

    for (const Material& mat : showcase.materials) {
        if (mat.name.empty() || mat.name.find("DefaultMaterial") != std::string::npos) {
            std::cerr << "Missing/default material name found in PBR Showcase: '" << mat.name << "'\n";
            return 1;
        }
        if (!std::isfinite(mat.roughness) || !std::isfinite(mat.metallic) ||
            !std::isfinite(mat.ior) || !std::isfinite(mat.emissionStrength) ||
            mat.ior <= 0.0f) {
            std::cerr << "Invalid PBR parameters in material '" << mat.name << "'\n";
            return 1;
        }
    }

    for (const Mesh& mesh : showcase.meshes) {
        if (mesh.vertices.empty() || mesh.indices.size() < 3u) {
            std::cerr << "Empty mesh '" << mesh.name << "' in PBR Showcase\n";
            return 1;
        }
        for (const Vertex& v : mesh.vertices) {
            const float nLen = glm::length(v.normal);
            if (!std::isfinite(nLen) || std::abs(nLen - 1.0f) > 1e-3f) {
                std::cerr << "Non-unit normal in mesh '" << mesh.name << "' (len=" << nLen << ")\n";
                return 1;
            }
        }
        for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3u) {
            const glm::vec3& p0 = mesh.vertices[mesh.indices[i + 0u]].position;
            const glm::vec3& p1 = mesh.vertices[mesh.indices[i + 1u]].position;
            const glm::vec3& p2 = mesh.vertices[mesh.indices[i + 2u]].position;
            const float area2 = glm::length(glm::cross(p1 - p0, p2 - p0));
            if (!std::isfinite(area2) || area2 <= 1e-12f) {
                std::cerr << "Degenerate triangle in mesh '" << mesh.name << "'\n";
                return 1;
            }
        }
    }

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string caseId = ParseCaseArg(argc, argv);
    if (caseId == "P04") return Run_P04();
    if (caseId == "P05") return Run_P05();
    if (caseId == "P07") return Run_P07();
    if (caseId == "P08") return Run_P08();
    if (caseId == "P09") return Run_P09();
    if (caseId == "P10") return Run_P10();
    if (caseId == "P12") return Run_P12();

    std::cerr << "Unknown --case argument: '" << caseId << "'\n";
    return 2;
}
