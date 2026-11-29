// Scene, Camera, Material/Mesh, ModelLoader, SceneSerializer & BuiltinScenes E2E Contract Tests
// Features F6-F10 (built iff RealityTransformerScene + RHI + Core exist).
// Public headers ONLY — never include tinyobjloader or nlohmann/json.

#include "e2e_gl_helpers.hpp"

#include "core/Input.h"
#include "core/Logger.h"
#include "core/Window.h"
#include "rhi/GLCheck.h"
#include "rhi/Texture2D.h"
#include "scene/BuiltinScenes.h"
#include "scene/Camera.h"
#include "scene/Entity.h"
#include "scene/Material.h"
#include "scene/Mesh.h"
#include "scene/ModelLoader.h"
#include "scene/Scene.h"
#include "scene/SceneSerializer.h"
#include "scene/Transform.h"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace RealityTransformer;

struct CliArgs {
    std::string caseId;
    std::string fixturesDir;
    std::string assetsDir;
    std::string outDir;
};

CliArgs ParseArgs(int argc, char** argv) {
    CliArgs args;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--case") {
            args.caseId = argv[++i];
        } else if (key == "--fixtures-dir") {
            args.fixturesDir = argv[++i];
        } else if (key == "--assets-dir") {
            args.assetsDir = argv[++i];
        } else if (key == "--out-dir") {
            args.outDir = argv[++i];
        }
    }
    return args;
}

fs::path ResolveFixturesDir(const CliArgs& args) {
    if (!args.fixturesDir.empty()) {
        return fs::path(args.fixturesDir);
    }
#ifdef REALITY_E2E_FIXTURES_DIR
    return fs::path(REALITY_E2E_FIXTURES_DIR);
#else
    return fs::path("tests/e2e/fixtures");
#endif
}

fs::path ResolveAssetsDir(const CliArgs& args) {
    if (!args.assetsDir.empty()) {
        return fs::path(args.assetsDir);
    }
#ifdef REALITY_ASSETS_DIR
    return fs::path(REALITY_ASSETS_DIR);
#else
    return BuiltinScenes::ResolveDefaultAssetsRoot();
#endif
}

fs::path MakeTempDir(const CliArgs& args, const std::string& tag) {
    if (!args.outDir.empty()) {
        fs::path d = fs::path(args.outDir) / tag;
        std::error_code ec;
        fs::create_directories(d, ec);
        return d;
    }
    fs::path d = fs::temp_directory_path() / ("rt_e2e_scene_" + tag);
    std::error_code ec;
    fs::remove_all(d, ec);
    fs::create_directories(d, ec);
    return d;
}

struct TempDirGuard {
    fs::path dir;
    bool removeOnExit = false;
    ~TempDirGuard() {
        if (removeOnExit && !dir.empty()) {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    }
};

std::optional<Window> CreateHiddenGL46Window(const char* title = "E2E_Scene_GL") {
    WindowSpec spec;
    spec.width = 320;
    spec.height = 240;
    spec.title = title;
    spec.visible = false;
    spec.debugContext = true;
    return Window::Create(spec);
}

bool NearFloat(float a, float b, float eps = 1e-4f) {
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= eps;
}

bool NearVec3(const glm::vec3& a, const glm::vec3& b, float eps = 1e-4f) {
    return NearFloat(a.x, b.x, eps) && NearFloat(a.y, b.y, eps) && NearFloat(a.z, b.z, eps);
}

bool NearMat3(const glm::mat3& a, const glm::mat3& b, float eps = 1e-4f) {
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 3; ++r) {
            if (!NearFloat(a[c][r], b[c][r], eps)) {
                return false;
            }
        }
    }
    return true;
}

bool NearMat4(const glm::mat4& a, const glm::mat4& b, float eps = 1e-4f) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            if (!NearFloat(a[c][r], b[c][r], eps)) {
                return false;
            }
        }
    }
    return true;
}

bool IsFiniteMat4(const glm::mat4& m) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            if (!std::isfinite(m[c][r])) {
                return false;
            }
        }
    }
    return true;
}

bool IsFiniteMat3(const glm::mat3& m) {
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 3; ++r) {
            if (!std::isfinite(m[c][r])) {
                return false;
            }
        }
    }
    return true;
}

#define CHECK_TRUE(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n"; \
            return 1; \
        } \
    } while (0)

// ============================================================================
// F6 — Scene Graph & Transform
// ============================================================================

int Run_F6_T1_01() {
    Transform tr;
    const glm::vec3 pos(2.0f, -3.0f, 5.0f);
    const glm::vec3 euler(15.0f, 45.0f, -30.0f);
    const glm::vec3 scl(2.0f, 0.5f, 3.0f);

    tr.SetPosition(pos);
    tr.SetEulerDegrees(euler);
    tr.SetScale(scl);

    const glm::mat4 expected =
        glm::translate(glm::mat4(1.0f), pos) *
        glm::mat4_cast(tr.GetRotation()) *
        glm::scale(glm::mat4(1.0f), scl);

    CHECK_TRUE(NearVec3(tr.GetPosition(), pos, 1e-5f), "Position mismatch");
    CHECK_TRUE(NearVec3(tr.GetScale(), scl, 1e-5f), "Scale mismatch");
    CHECK_TRUE(NearMat4(tr.GetLocalMatrix(), expected, 1e-5f), "LocalMatrix != T*R*S");
    CHECK_TRUE(NearMat4(tr.GetWorldMatrix(), expected, 1e-5f), "WorldMatrix != T*R*S");

    const glm::mat3 expectedNorm = glm::transpose(glm::inverse(glm::mat3(expected)));
    CHECK_TRUE(NearMat3(tr.GetNormalMatrix(), expectedNorm, 1e-5f), "NormalMatrix != transpose(inverse(M3))");
    return 0;
}

int Run_F6_T1_02() {
    Scene scene;
    const uint32_t a = scene.CreateEntity("A");
    const uint32_t b = scene.CreateEntity("B");
    const uint32_t c = scene.CreateEntity("C");

    scene.entities[a].transform.SetPosition(glm::vec3(1.0f, 2.0f, 3.0f));
    scene.entities[a].transform.SetEulerDegrees(glm::vec3(0.0f, 90.0f, 0.0f));
    scene.entities[a].transform.SetScale(glm::vec3(2.0f));

    scene.entities[b].transform.SetPosition(glm::vec3(0.0f, 1.0f, 0.0f));
    scene.entities[b].transform.SetEulerDegrees(glm::vec3(0.0f, 0.0f, 45.0f));
    scene.entities[b].transform.SetScale(glm::vec3(1.0f, 0.5f, 1.0f));

    scene.entities[c].transform.SetPosition(glm::vec3(3.0f, 0.0f, 0.0f));
    scene.entities[c].transform.SetEulerDegrees(glm::vec3(30.0f, 0.0f, 0.0f));

    CHECK_TRUE(scene.SetEntityParent(b, static_cast<int32_t>(a)), "SetEntityParent(B, A) failed");
    CHECK_TRUE(scene.SetEntityParent(c, static_cast<int32_t>(b)), "SetEntityParent(C, B) failed");
    CHECK_TRUE(scene.UpdateTransforms(), "Initial UpdateTransforms should return true");

    const glm::mat4 expectedC =
        scene.entities[a].transform.GetLocalMatrix() *
        scene.entities[b].transform.GetLocalMatrix() *
        scene.entities[c].transform.GetLocalMatrix();

    CHECK_TRUE(NearMat4(scene.entities[c].transform.GetWorldMatrix(), expectedC, 1e-5f),
               "3-level hierarchy world(C) != local(A)*local(B)*local(C)");
    return 0;
}

int Run_F6_T1_03() {
    Scene scene;
    const uint32_t parent = scene.CreateEntity("Parent");
    const uint32_t child = scene.CreateEntity("Child");
    CHECK_TRUE(scene.SetEntityParent(child, static_cast<int32_t>(parent)), "Parenting failed");
    scene.entities[child].transform.SetPosition(glm::vec3(1.0f, 0.0f, 0.0f));

    CHECK_TRUE(scene.UpdateTransforms(), "First UpdateTransforms should return true");
    CHECK_TRUE(!scene.UpdateTransforms(), "Repeat UpdateTransforms without edits should return false");

    scene.entities[parent].transform.SetPosition(glm::vec3(0.0f, 5.0f, 0.0f));
    CHECK_TRUE(scene.entities[parent].transform.IsDirty(), "Parent transform should be dirty after SetPosition");
    CHECK_TRUE(scene.UpdateTransforms(), "UpdateTransforms after parent edit should return true");
    CHECK_TRUE(!scene.UpdateTransforms(), "Second UpdateTransforms after propagation should return false");

    const glm::vec3 childWorldPos = glm::vec3(scene.entities[child].transform.GetWorldMatrix()[3]);
    CHECK_TRUE(NearVec3(childWorldPos, glm::vec3(1.0f, 5.0f, 0.0f), 1e-5f),
               "Descendant world position did not propagate from parent edit");
    return 0;
}

int Run_F6_T1_04() {
    Transform src;
    src.SetPosition(glm::vec3(4.0f, -1.5f, 2.25f));
    src.SetEulerDegrees(glm::vec3(20.0f, -35.0f, 10.0f));
    src.SetScale(glm::vec3(1.5f, 0.75f, 2.25f));
    const glm::mat4 origMat = src.GetLocalMatrix();

    Transform dst;
    dst.SetFromMatrix(origMat);
    CHECK_TRUE(NearVec3(dst.GetPosition(), glm::vec3(4.0f, -1.5f, 2.25f), 1e-4f), "SetFromMatrix pos mismatch");
    CHECK_TRUE(NearVec3(dst.GetScale(), glm::vec3(1.5f, 0.75f, 2.25f), 1e-4f), "SetFromMatrix scale mismatch");
    CHECK_TRUE(NearMat4(dst.GetLocalMatrix(), origMat, 1e-4f), "SetFromMatrix matrix mismatch");

    // Negative determinant mirror matrix
    const glm::mat4 mirrorMat =
        glm::translate(glm::mat4(1.0f), glm::vec3(-2.0f, 3.0f, 1.0f)) *
        glm::mat4_cast(glm::quat(glm::radians(glm::vec3(10.0f, 25.0f, -15.0f)))) *
        glm::scale(glm::mat4(1.0f), glm::vec3(-1.0f, 2.0f, 1.5f));
    Transform mirrorTr;
    mirrorTr.SetFromMatrix(mirrorMat);
    CHECK_TRUE(NearMat4(mirrorTr.GetLocalMatrix(), mirrorMat, 1e-4f), "SetFromMatrix negative-scale mirror mismatch");
    return 0;
}

int Run_F6_T1_05() {
    Scene scene;
    scene.ClearGeometryDirty();
    CHECK_TRUE(!scene.IsGeometryDirty(), "ClearGeometryDirty failed");

    const uint32_t p = scene.CreateEntity("Parent");
    const uint32_t c = scene.CreateEntity("Child");
    CHECK_TRUE(scene.IsGeometryDirty(), "CreateEntity should set geometryDirty");
    CHECK_TRUE(scene.entities[p].id == 1u && scene.entities[c].id == 2u, "Sequential entity IDs mismatch");

    scene.ClearGeometryDirty();
    CHECK_TRUE(scene.SetEntityParent(c, static_cast<int32_t>(p)), "Attach failed");
    CHECK_TRUE(scene.IsGeometryDirty(), "SetEntityParent should mark geometryDirty");
    CHECK_TRUE(scene.entities[p].children.size() == 1u && scene.entities[p].children[0] == c,
               "Parent children vector missing child");
    CHECK_TRUE(scene.entities[c].parentIndex == static_cast<int32_t>(p), "Child parentIndex mismatch");

    scene.entities[p].transform.Translate(glm::vec3(2.0f, 3.0f, 4.0f));
    scene.entities[p].transform.Rotate(glm::angleAxis(glm::radians(90.0f), glm::vec3(0.0f, 1.0f, 0.0f)));
    CHECK_TRUE(NearVec3(scene.entities[p].transform.GetPosition(), glm::vec3(2.0f, 3.0f, 4.0f), 1e-5f),
               "Translate mismatch");

    CHECK_TRUE(scene.SetEntityParent(c, Entity::kInvalidIndex), "Unparenting failed");
    CHECK_TRUE(scene.entities[c].parentIndex == Entity::kInvalidIndex, "Child parentIndex not reset");
    CHECK_TRUE(scene.entities[p].children.empty(), "Parent children vector not cleared on unparent");
    return 0;
}

int Run_F6_T2_01() {
    Scene scene;
    const uint32_t e0 = scene.CreateEntity("E0");
    const uint32_t e1 = scene.CreateEntity("E1");
    const uint32_t e2 = scene.CreateEntity("E2");

    CHECK_TRUE(scene.SetEntityParent(e1, static_cast<int32_t>(e0)), "Link e1->e0 failed");
    CHECK_TRUE(scene.SetEntityParent(e2, static_cast<int32_t>(e1)), "Link e2->e1 failed");

    CHECK_TRUE(!scene.SetEntityParent(e0, static_cast<int32_t>(e0)), "Self-parenting must return false");
    CHECK_TRUE(!scene.SetEntityParent(e0, static_cast<int32_t>(e2)), "Cyclic hierarchy must return false");

    CHECK_TRUE(scene.entities[e0].parentIndex == Entity::kInvalidIndex, "e0 parentIndex corrupted");
    CHECK_TRUE(scene.entities[e1].parentIndex == static_cast<int32_t>(e0), "e1 parentIndex corrupted");
    CHECK_TRUE(scene.entities[e2].parentIndex == static_cast<int32_t>(e1), "e2 parentIndex corrupted");
    CHECK_TRUE(scene.entities[e2].children.empty(), "e2 children corrupted");
    return 0;
}

int Run_F6_T2_02() {
    Scene scene;
    const uint32_t e0 = scene.CreateEntity("E0");
    CHECK_TRUE(!scene.SetEntityParent(999u, static_cast<int32_t>(e0)), "OOB child index must return false");
    CHECK_TRUE(!scene.SetEntityParent(e0, 999), "OOB positive parent index must return false");
    CHECK_TRUE(!scene.SetEntityParent(e0, -5), "OOB negative parent index (!= -1) must return false");
    CHECK_TRUE(scene.entities[e0].parentIndex == Entity::kInvalidIndex, "e0 parent mutated on OOB failure");
    return 0;
}

int Run_F6_T2_03() {
    Transform tr;
    tr.SetPosition(glm::vec3(1.0f, 2.0f, 3.0f));
    tr.SetScale(0.0f);
    tr.UpdateMatrices();

    CHECK_TRUE(IsFiniteMat4(tr.GetWorldMatrix()), "Zero-scale WorldMatrix produced NaN/Inf");
    CHECK_TRUE(IsFiniteMat3(tr.GetNormalMatrix()), "Zero-scale NormalMatrix produced NaN/Inf");
    CHECK_TRUE(NearMat3(tr.GetNormalMatrix(), glm::mat3(1.0f), 1e-6f),
               "Singular transform NormalMatrix did not fall back to identity");
    return 0;
}

int Run_F6_T2_04() {
    Transform tr;
    tr.SetRotation(glm::quat(0.0f, 0.0f, 0.0f, 0.0f));
    const glm::quat q1 = tr.GetRotation();
    CHECK_TRUE(std::isfinite(q1.w) && std::isfinite(q1.x) && std::isfinite(q1.y) && std::isfinite(q1.z),
               "Zero SetRotation produced NaN");
    CHECK_TRUE(NearFloat(glm::dot(q1, q1), 1.0f, 1e-5f), "Zero SetRotation did not normalize to unit quat");

    tr.Rotate(glm::quat(0.0f, 0.0f, 0.0f, 0.0f));
    CHECK_TRUE(IsFiniteMat4(tr.GetWorldMatrix()), "Zero Rotate produced NaN in WorldMatrix");
    return 0;
}

int Run_F6_T2_05(const CliArgs& args) {
    Scene scene;
    scene.AddMaterial(Material{});
    scene.AddMesh(Mesh::CreateUVSphere(0.5f, 8u, 12u));
    scene.CreateEntity("Temp", 0, 0);
    scene.ClearGeometryDirty();
    scene.ClearMaterialsDirty();
    scene.ClearEnvironmentDirty();

    scene.Clear();
    CHECK_TRUE(scene.entities.empty() && scene.meshes.empty() && scene.materials.empty(),
               "Scene::Clear did not empty vectors");
    CHECK_TRUE(scene.IsGeometryDirty() && scene.IsMaterialsDirty() && scene.IsEnvironmentDirty(),
               "Scene::Clear did not reset dirty flags");
    const uint32_t nextId = scene.CreateEntity("AfterClear");
    CHECK_TRUE(scene.entities[nextId].id == 1u, "Scene::Clear did not reset entity ID counter");

    const fs::path cycleJson = ResolveFixturesDir(args) / "scenes" / "invalid_cycle.json";
    CHECK_TRUE(fs::exists(cycleJson), "Missing fixture scenes/invalid_cycle.json");
    const SerializeResult res = SceneSerializer::LoadFromFile(scene, cycleJson);
    CHECK_TRUE(!res.success && !res.error.empty(), "invalid_cycle.json must be rejected");
    CHECK_TRUE(scene.entities.size() == 1u && scene.entities[0].name == "AfterClear",
               "Failed cycle JSON load corrupted pre-existing scene");
    return 0;
}

// ============================================================================
// F7 — Dirty-Flag Perspective Camera
// ============================================================================

int Run_F7_T1_01() {
    Camera cam;
    cam.SetViewportSize(1280u, 720u);
    const glm::vec3 pos(2.0f, 3.0f, 5.0f);
    const glm::vec3 target(0.0f, 1.0f, 0.0f);
    cam.LookAt(pos, target);

    const glm::mat4& view = cam.GetView();
    const glm::mat4& invView = cam.GetInvView();
    const glm::mat4& proj = cam.GetProjection();
    const glm::mat4& invProj = cam.GetInvProjection();

    CHECK_TRUE(NearMat4(view * invView, glm::mat4(1.0f), 1e-4f), "view * invView != I");
    CHECK_TRUE(NearMat4(proj * invProj, glm::mat4(1.0f), 1e-4f), "proj * invProj != I");
    CHECK_TRUE(NearVec3(cam.GetForward(), glm::normalize(target - pos), 1e-4f),
               "LookAt forward vector mismatch");
    return 0;
}

int Run_F7_T1_02() {
    Camera cam;
    CHECK_TRUE(cam.IsDirty(), "Fresh camera should start dirty");
    CHECK_TRUE(cam.ConsumeDirtyFlag(), "First ConsumeDirtyFlag should return true");
    CHECK_TRUE(!cam.ConsumeDirtyFlag(), "Second ConsumeDirtyFlag should return false");

    cam.SetPosition(glm::vec3(1.0f, 2.0f, 3.0f));
    CHECK_TRUE(cam.IsDirty(), "SetPosition must set dirty");
    CHECK_TRUE(cam.ConsumeDirtyFlag(), "Consume after SetPosition");

    cam.SetYawPitch(-45.0f, 15.0f);
    CHECK_TRUE(cam.IsDirty(), "SetYawPitch must set dirty");
    CHECK_TRUE(cam.ConsumeDirtyFlag(), "Consume after SetYawPitch");

    cam.SetFovDegrees(60.0f);
    CHECK_TRUE(cam.IsDirty(), "SetFovDegrees must set dirty");
    CHECK_TRUE(cam.ConsumeDirtyFlag(), "Consume after SetFovDegrees");

    cam.SetNearFar(0.1f, 250.0f);
    CHECK_TRUE(cam.IsDirty(), "SetNearFar must set dirty");
    CHECK_TRUE(cam.ConsumeDirtyFlag(), "Consume after SetNearFar");
    return 0;
}

int Run_F7_T1_03() {
    auto win = CreateHiddenGL46Window("E2E_F7_T1_03");
    CHECK_TRUE(win.has_value(), "Failed to create hidden GL 4.6 window");

    Input::Init(win->GetNativeWindow());
    Input::SetViewportFocused(true);
    Input::SetViewportHovered(true);

    Camera cam;
    cam.LookAt(glm::vec3(0.0f, 0.0f, 5.0f), glm::vec3(0.0f, 0.0f, 0.0f));
    cam.SetMoveSpeed(10.0f);
    cam.ConsumeDirtyFlag();

    // W moves along Forward (-Z)
    const glm::vec3 p0 = cam.GetPosition();
    Input::BeginFrame();
    Input::OnKeyEvent(GLFW_KEY_W, GLFW_PRESS);
    CHECK_TRUE(cam.UpdateFromInput(0.1f, false), "W move UpdateFromInput should return true");
    CHECK_TRUE(cam.IsDirty(), "W move should mark camera dirty");
    CHECK_TRUE(NearVec3(cam.GetPosition() - p0, cam.GetForward() * 1.0f, 1e-4f), "W move delta mismatch");
    Input::OnKeyEvent(GLFW_KEY_W, GLFW_RELEASE);
    cam.ConsumeDirtyFlag();

    // D moves along Right (+X)
    const glm::vec3 p1 = cam.GetPosition();
    Input::BeginFrame();
    Input::OnKeyEvent(GLFW_KEY_D, GLFW_PRESS);
    CHECK_TRUE(cam.UpdateFromInput(0.1f, false), "D move should return true");
    CHECK_TRUE(NearVec3(cam.GetPosition() - p1, cam.GetRight() * 1.0f, 1e-4f), "D move delta mismatch");
    Input::OnKeyEvent(GLFW_KEY_D, GLFW_RELEASE);

    // E moves along WorldUp (+Y)
    const glm::vec3 p2 = cam.GetPosition();
    Input::BeginFrame();
    Input::OnKeyEvent(GLFW_KEY_E, GLFW_PRESS);
    CHECK_TRUE(cam.UpdateFromInput(0.1f, false), "E move should return true");
    CHECK_TRUE(NearVec3(cam.GetPosition() - p2, glm::vec3(0.0f, 1.0f, 0.0f), 1e-4f), "E move delta mismatch");
    Input::OnKeyEvent(GLFW_KEY_E, GLFW_RELEASE);

    // A, S, Q reverse directions
    cam.ConsumeDirtyFlag();
    const glm::vec3 p3 = cam.GetPosition();
    Input::BeginFrame();
    Input::OnKeyEvent(GLFW_KEY_S, GLFW_PRESS);
    Input::OnKeyEvent(GLFW_KEY_A, GLFW_PRESS);
    Input::OnKeyEvent(GLFW_KEY_Q, GLFW_PRESS);
    CHECK_TRUE(cam.UpdateFromInput(0.1f, false), "SAQ move should return true");
    const glm::vec3 expectedDir = glm::normalize(-cam.GetForward() - cam.GetRight() - glm::vec3(0.0f, 1.0f, 0.0f));
    CHECK_TRUE(NearVec3(cam.GetPosition() - p3, expectedDir * 1.0f, 1e-4f), "SAQ combined delta mismatch");
    Input::Shutdown();
    return 0;
}

int Run_F7_T1_04() {
    auto win = CreateHiddenGL46Window("E2E_F7_T1_04");
    CHECK_TRUE(win.has_value(), "Failed to create hidden GL 4.6 window");

    Input::Init(win->GetNativeWindow());
    Input::SetViewportHovered(true);
    Input::SetViewportFocused(true);

    Camera cam;
    cam.SetYawPitch(-90.0f, 0.0f);
    cam.SetMouseSensitivity(0.20f);
    cam.ConsumeDirtyFlag();

    // Frame 1: RMB press captures cursor without delta jump
    Input::BeginFrame();
    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_PRESS);
    cam.UpdateFromInput(0.016f, true);
    CHECK_TRUE(Input::IsCursorCaptured(), "RMB press should capture cursor");

    // Frame 2: two cursor position updates produce delta (+50, +20)
    Input::BeginFrame();
    Input::OnCursorPosEvent(100.0, 100.0);
    Input::OnCursorPosEvent(150.0, 120.0);
    const bool changed = cam.UpdateFromInput(0.016f, true);
    CHECK_TRUE(changed && cam.IsDirty(), "Mouse look delta should update and dirty camera");
    CHECK_TRUE(NearFloat(cam.GetYawDegrees(), -90.0f + 50.0f * 0.20f, 1e-4f), "Yaw delta mismatch");
    CHECK_TRUE(NearFloat(cam.GetPitchDegrees(), 0.0f - 20.0f * 0.20f, 1e-4f), "Pitch delta mismatch");

    // Release RMB
    Input::BeginFrame();
    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_RELEASE);
    cam.UpdateFromInput(0.016f, true);
    CHECK_TRUE(!Input::IsCursorCaptured(), "RMB release should release cursor capture");
    Input::Shutdown();
    return 0;
}

int Run_F7_T1_05() {
    Camera cam;
    cam.SetViewportSize(800u, 800u);
    CHECK_TRUE(NearFloat(cam.GetAspectRatio(), 1.0f, 1e-5f), "Initial 800x800 aspect ratio != 1.0");
    cam.ConsumeDirtyFlag();
    const glm::mat4 prevProj = cam.GetProjection();

    cam.SetViewportSize(1920u, 1080u);
    CHECK_TRUE(NearFloat(cam.GetAspectRatio(), 16.0f / 9.0f, 1e-5f), "Aspect ratio != 16/9");
    CHECK_TRUE(cam.IsDirty(), "SetViewportSize change must set dirty");
    CHECK_TRUE(!NearMat4(cam.GetProjection(), prevProj, 1e-4f), "Projection did not update");

    cam.ConsumeDirtyFlag();
    cam.SetViewportSize(1920u, 1080u);
    CHECK_TRUE(!cam.IsDirty(), "Identical SetViewportSize must not mark dirty");
    return 0;
}

int Run_F7_T2_01() {
    Camera cam;
    cam.SetViewportSize(800u, 600u);
    cam.ConsumeDirtyFlag();

    cam.SetViewportSize(0u, 0u);
    cam.SetViewportSize(0u, 720u);
    cam.SetViewportSize(1280u, 0u);

    CHECK_TRUE(cam.GetViewportWidth() == 800u && cam.GetViewportHeight() == 600u,
               "Zero viewport dimensions modified viewport");
    CHECK_TRUE(NearFloat(cam.GetAspectRatio(), 800.0f / 600.0f, 1e-5f), "Aspect ratio altered by 0 dims");
    CHECK_TRUE(!cam.IsDirty(), "Ignored zero viewport should not set dirty");
    CHECK_TRUE(IsFiniteMat4(cam.GetProjection()) && IsFiniteMat4(cam.GetInvProjection()),
               "Projection became non-finite");
    return 0;
}

int Run_F7_T2_02() {
    Camera cam;
    cam.SetYawPitch(0.0f, 120.0f);
    CHECK_TRUE(NearFloat(cam.GetPitchDegrees(), 89.0f, 1e-4f), "Upper pitch not clamped to 89");
    cam.SetYawPitch(0.0f, -120.0f);
    CHECK_TRUE(NearFloat(cam.GetPitchDegrees(), -89.0f, 1e-4f), "Lower pitch not clamped to -89");
    CHECK_TRUE(std::isfinite(cam.GetRight().x) && glm::length(cam.GetRight()) > 0.9f,
               "Degenerate Right vector at clamped pitch");

    auto win = CreateHiddenGL46Window("E2E_F7_T2_02");
    CHECK_TRUE(win.has_value(), "GL window failed");
    Input::Init(win->GetNativeWindow());
    Input::SetViewportHovered(true);
    Input::BeginFrame();
    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_PRESS);
    cam.UpdateFromInput(0.016f, true);
    Input::BeginFrame();
    Input::OnCursorPosEvent(0.0, 0.0);
    Input::OnCursorPosEvent(0.0, -100000.0);
    cam.UpdateFromInput(0.016f, true);
    CHECK_TRUE(cam.GetPitchDegrees() <= 89.0f && cam.GetPitchDegrees() >= -89.0f,
               "Extreme mouse look bypassed [-89, 89] pitch clamp");
    Input::Shutdown();
    return 0;
}

int Run_F7_T2_03() {
    Camera cam;
    cam.SetFovDegrees(1.0f);
    CHECK_TRUE(NearFloat(cam.GetFovDegrees(), 15.0f, 1e-4f), "FOV lower bound not clamped to 15");
    cam.SetFovDegrees(175.0f);
    CHECK_TRUE(NearFloat(cam.GetFovDegrees(), 110.0f, 1e-4f), "FOV upper bound not clamped to 110");

    cam.SetNearFar(-1.0f, -5.0f);
    CHECK_TRUE(cam.GetNearPlane() >= 1e-4f && cam.GetFarPlane() > cam.GetNearPlane(),
               "Near/Far clamping failed");
    CHECK_TRUE(IsFiniteMat4(cam.GetProjection()) && IsFiniteMat4(cam.GetInvProjection()),
               "Clamped Near/Far produced non-finite projection");
    return 0;
}

int Run_F7_T2_04() {
    Camera cam;
    const glm::vec3 p(3.0f, 4.0f, 5.0f);
    cam.LookAt(p, p);
    CHECK_TRUE(NearVec3(cam.GetPosition(), p, 1e-5f), "Degenerate LookAt failed to set position");
    CHECK_TRUE(IsFiniteMat4(cam.GetView()) && IsFiniteMat4(cam.GetInvView()),
               "Degenerate LookAt produced non-finite View");

    auto win = CreateHiddenGL46Window("E2E_F7_T2_04");
    CHECK_TRUE(win.has_value(), "GL window failed");
    Input::Init(win->GetNativeWindow());
    Input::SetViewportFocused(false);
    Input::SetViewportHovered(false);
    cam.ConsumeDirtyFlag();

    Input::BeginFrame();
    Input::OnKeyEvent(GLFW_KEY_W, GLFW_PRESS);
    CHECK_TRUE(!cam.UpdateFromInput(0.1f, true), "Unfocused viewport should not move camera");
    CHECK_TRUE(!cam.IsDirty(), "Unfocused viewport should not dirty camera");

    Input::SetViewportFocused(true);
    CHECK_TRUE(!cam.UpdateFromInput(0.0f, true), "Zero deltaTime should not move camera");
    CHECK_TRUE(NearVec3(cam.GetPosition(), p, 1e-5f), "Position moved on dt=0 or unfocused");
    Input::Shutdown();
    return 0;
}

int Run_F7_T2_05() {
    auto win = CreateHiddenGL46Window("E2E_F7_T2_05");
    CHECK_TRUE(win.has_value(), "GL window failed");
    Input::Init(win->GetNativeWindow());
    Input::SetViewportHovered(true);
    Input::SetViewportFocused(true);

    Camera cam;
    cam.SetFovDegrees(45.0f);
    cam.SetMoveSpeed(4.0f);
    cam.ConsumeDirtyFlag();

    // Scroll without RMB zooms FOV and sets dirty
    Input::BeginFrame();
    Input::OnScrollEvent(0.0, 2.0);
    CHECK_TRUE(cam.UpdateFromInput(0.016f, true), "Scroll without RMB should zoom FOV");
    CHECK_TRUE(cam.IsDirty(), "FOV zoom scroll must mark dirty");
    CHECK_TRUE(cam.GetFovDegrees() < 45.0f, "Positive scroll should zoom in (lower FOV)");
    cam.ConsumeDirtyFlag();

    // Scroll with RMB adjusts moveSpeed without setting dirty
    Input::BeginFrame();
    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_PRESS);
    Input::OnScrollEvent(0.0, 3.0);
    const bool changed = cam.UpdateFromInput(0.016f, true);
    CHECK_TRUE(!changed && !cam.IsDirty(), "Scroll with RMB must NOT mark camera dirty");
    CHECK_TRUE(cam.GetMoveSpeed() > 4.0f && cam.GetMoveSpeed() <= 100.0f,
               "Scroll with RMB did not adjust moveSpeed cleanly");

    // Extreme negative scroll clamps moveSpeed >= 0.25
    Input::BeginFrame();
    Input::OnScrollEvent(0.0, -500.0);
    cam.UpdateFromInput(0.016f, true);
    CHECK_TRUE(NearFloat(cam.GetMoveSpeed(), 0.25f, 1e-4f), "moveSpeed lower clamp failed");
    Input::Shutdown();
    return 0;
}

// ============================================================================
// F8 — PBR Material & Mesh Representation
// ============================================================================

int Run_F8_T1_01() {
    Material m;
    m.name = "TestMat";
    m.albedo = glm::vec3(0.4f, 0.6f, 0.2f);
    m.roughness = 0.25f;
    m.metallic = 0.8f;
    m.ior = 1.45f;
    m.transmission = 0.3f;
    m.absorptionDensity = 1.2f;
    m.flags = MaterialFlags::DoubleSided;

    CHECK_TRUE(!m.IsEmissive(), "Default emission should not be emissive");
    m.emissionColor = glm::vec3(1.0f, 0.5f, 0.2f);
    m.emissionStrength = 0.0f;
    CHECK_TRUE(!m.IsEmissive(), "Strength 0 must not be emissive");
    m.emissionStrength = 3.0f;
    CHECK_TRUE(m.IsEmissive(), "Positive strength + color must be emissive");
    m.emissionColor = glm::vec3(0.0f);
    CHECK_TRUE(!m.IsEmissive(), "Black emissionColor must not be emissive");
    return 0;
}

int Run_F8_T1_02() {
    static_assert(sizeof(Vertex) == 32, "Vertex must be 32 bytes");
    static_assert(std::is_trivially_copyable_v<Vertex>, "Vertex must be trivially copyable");

    const Mesh sphere = Mesh::CreateUVSphere(0.5f, 16u, 24u, "TestSphere");
    CHECK_TRUE(!sphere.vertices.empty() && !sphere.indices.empty(), "UVSphere empty");
    CHECK_TRUE(sphere.indices.size() % 3u == 0u, "UVSphere indices not divisible by 3");
    CHECK_TRUE(sphere.GetTriangleCount() == sphere.indices.size() / 3u, "GetTriangleCount mismatch");
    CHECK_TRUE(sphere.localBounds.IsValid(), "UVSphere localBounds invalid");
    CHECK_TRUE(sphere.localBounds.min.y <= -0.499f && sphere.localBounds.max.y >= 0.499f,
               "UVSphere bounds do not span [-0.5, 0.5]");

    for (const Vertex& v : sphere.vertices) {
        CHECK_TRUE(std::isfinite(v.position.x) && std::isfinite(v.position.y) && std::isfinite(v.position.z),
                   "Non-finite sphere position");
        const float nLen = glm::length(v.normal);
        CHECK_TRUE(NearFloat(nLen, 1.0f, 1e-3f), "Sphere normal not unit length");
    }
    return 0;
}

int Run_F8_T1_03() {
    Mesh m;
    m.vertices = {
        Vertex{ glm::vec3(-2.0f, 1.0f, 0.5f), glm::vec3(0, 1, 0), glm::vec2(0) },
        Vertex{ glm::vec3( 4.0f, 5.0f, -3.5f), glm::vec3(0, 1, 0), glm::vec2(0) },
        Vertex{ glm::vec3( 1.0f, -1.0f, 2.5f), glm::vec3(0, 1, 0), glm::vec2(0) },
    };
    m.indices = { 0u, 1u, 2u };
    m.ComputeBounds();

    CHECK_TRUE(m.localBounds.IsValid(), "Computed AABB invalid");
    CHECK_TRUE(NearVec3(m.localBounds.min, glm::vec3(-2.0f, -1.0f, -3.5f), 1e-5f), "AABB min mismatch");
    CHECK_TRUE(NearVec3(m.localBounds.max, glm::vec3( 4.0f,  5.0f,  2.5f), 1e-5f), "AABB max mismatch");
    CHECK_TRUE(NearVec3(m.localBounds.Center(), glm::vec3(1.0f, 2.0f, -0.5f), 1e-5f), "AABB center mismatch");
    CHECK_TRUE(NearVec3(m.localBounds.Extent(), glm::vec3(6.0f, 6.0f, 6.0f), 1e-5f), "AABB extent mismatch");
    return 0;
}

int Run_F8_T1_04() {
    auto win = CreateHiddenGL46Window("E2E_F8_T1_04");
    CHECK_TRUE(win.has_value(), "GL window failed");

    Mesh sphere = Mesh::CreateUVSphere(0.5f, 8u, 12u);
    CHECK_TRUE(!sphere.IsUploaded(), "Fresh mesh should not be uploaded");
    CHECK_TRUE(sphere.UploadToGPU(), "UploadToGPU failed");
    CHECK_TRUE(sphere.IsUploaded(), "IsUploaded should be true after upload");
    CHECK_TRUE(sphere.GetVAO() != nullptr && sphere.GetVAO()->IsValid(), "GetVAO invalid");

    sphere.MarkGPUDirty();
    CHECK_TRUE(!sphere.IsUploaded(), "MarkGPUDirty should clear IsUploaded()");
    CHECK_TRUE(sphere.EnsureGPUUploaded(), "EnsureGPUUploaded failed");
    CHECK_TRUE(sphere.IsUploaded(), "EnsureGPUUploaded did not clear dirty state");

    sphere.ReleaseGPU();
    CHECK_TRUE(!sphere.IsUploaded() && sphere.GetVAO() == nullptr, "ReleaseGPU did not clear handles");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F8_T1_04"), "Dirty GL state after Mesh GPU ops");
    return 0;
}

int Run_F8_T1_05() {
    auto win = CreateHiddenGL46Window("E2E_F8_T1_05");
    CHECK_TRUE(win.has_value(), "GL window failed");

    Mesh orig = Mesh::CreateUVSphere(0.5f, 8u, 12u);
    CHECK_TRUE(orig.UploadToGPU(), "Original upload failed");

    {
        Mesh copyCtor(orig);
        CHECK_TRUE(copyCtor.vertices.size() == orig.vertices.size(), "Copy ctor vertex size mismatch");
        CHECK_TRUE(copyCtor.indices.size() == orig.indices.size(), "Copy ctor index size mismatch");
        CHECK_TRUE(!copyCtor.IsUploaded() && copyCtor.GetVAO() == nullptr,
                   "Copied mesh must not share GPU handles");
        CHECK_TRUE(copyCtor.UploadToGPU(), "Copied mesh UploadToGPU failed");

        Mesh copyAssign;
        copyAssign = orig;
        CHECK_TRUE(!copyAssign.IsUploaded(), "Copy-assigned mesh must reset GPU dirty state");
    }

    // Original VAO must remain valid after copies are destroyed
    CHECK_TRUE(orig.IsUploaded() && orig.GetVAO() != nullptr && orig.GetVAO()->IsValid(),
               "Destroying mesh copies corrupted original GPU VAO");
    orig.ReleaseGPU();
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F8_T1_05"), "GL state not clean");
    return 0;
}

int Run_F8_T2_01() {
    auto win = CreateHiddenGL46Window("E2E_F8_T2_01");
    CHECK_TRUE(win.has_value(), "GL window failed");

    Mesh empty;
    empty.ComputeBounds();
    CHECK_TRUE(!empty.localBounds.IsValid(), "Empty mesh ComputeBounds should be invalid AABB");
    CHECK_TRUE(empty.GetTriangleCount() == 0u && empty.GetIndexCount() == 0u, "Empty mesh counts nonzero");
    CHECK_TRUE(!empty.UploadToGPU(), "Empty mesh UploadToGPU must return false");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F8_T2_01"), "GL state not clean after empty UploadToGPU");
    return 0;
}

int Run_F8_T2_02() {
    const Mesh m1 = Mesh::CreateUVSphere(0.0f, 0u, 0u, "ZeroSphere");
    const Mesh m2 = Mesh::CreateUVSphere(-2.0f, 1u, 2u, "NegSphere");

    for (const Mesh* m : { &m1, &m2 }) {
        CHECK_TRUE(!m->vertices.empty() && !m->indices.empty(), "Clamped UVSphere should be non-empty");
        CHECK_TRUE(m->localBounds.IsValid(), "Clamped UVSphere bounds invalid");
        for (const Vertex& v : m->vertices) {
            CHECK_TRUE(std::isfinite(v.position.x) && std::isfinite(v.position.y) && std::isfinite(v.position.z),
                       "NaN/Inf in degenerate UVSphere");
            CHECK_TRUE(std::isfinite(v.normal.x) && std::isfinite(v.normal.y) && std::isfinite(v.normal.z),
                       "NaN/Inf normal in degenerate UVSphere");
        }
    }
    return 0;
}

int Run_F8_T2_03() {
    Material m;
    m.roughness = -0.5f;
    m.metallic = 3.0f;
    m.ior = 0.0f;
    m.transmission = 1.5f;
    m.emissionColor = glm::vec3(10.0f, 10.0f, 10.0f);
    m.emissionStrength = 0.0f;
    CHECK_TRUE(!m.IsEmissive(), "Strength 0 must not be emissive");

    m.emissionStrength = -2.0f;
    CHECK_TRUE(!m.IsEmissive(), "Negative emissionStrength must not be emissive");

    // Verify SceneSerializer rejects NaN material fields cleanly
    Scene s;
    const std::string badMatJson = R"({
        "schemaVersion": 1,
        "materials": [{"name": "NaNMat", "albedo": [0.5, 0.5, 0.5], "roughness": "nan"}]
    })";
    const SerializeResult res = SceneSerializer::DeserializeFromString(s, badMatJson);
    CHECK_TRUE(!res.success && !res.error.empty(), "Non-numeric/NaN material should fail SceneSerializer");
    return 0;
}

int Run_F8_T2_04() {
    auto win = CreateHiddenGL46Window("E2E_F8_T2_04");
    CHECK_TRUE(win.has_value(), "GL window failed");

    Mesh m;
    m.vertices = {
        Vertex{ glm::vec3(0, 0, 0), glm::vec3(0, 0, 1), glm::vec2(0) },
        Vertex{ glm::vec3(1, 0, 0), glm::vec3(0, 0, 1), glm::vec2(1, 0) },
        Vertex{ glm::vec3(0, 1, 0), glm::vec3(0, 0, 1), glm::vec2(0, 1) },
    };
    m.indices = { 0u, 1u, 2u, 0u, 99u }; // unaligned count=5 + OOB index
    CHECK_TRUE(m.GetTriangleCount() == 1u, "GetTriangleCount should floor division by 3");
    m.ComputeBounds();
    CHECK_TRUE(m.localBounds.IsValid(), "ComputeBounds failed on valid vertices");
    CHECK_TRUE(m.UploadToGPU(), "UploadToGPU failed");
    m.ReleaseGPU();
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F8_T2_04"), "GL state dirty");
    return 0;
}

int Run_F8_T2_05() {
    AABB invalid;
    CHECK_TRUE(!invalid.IsValid(), "Default AABB must be invalid");
    CHECK_TRUE(NearVec3(invalid.Center(), glm::vec3(0.0f), 1e-6f), "Invalid AABB Center() != 0");
    CHECK_TRUE(NearVec3(invalid.Extent(), glm::vec3(0.0f), 1e-6f), "Invalid AABB Extent() != 0");

    AABB box;
    box.Expand(glm::vec3(1.0f, 2.0f, 3.0f));
    box.Expand(invalid); // must be no-op
    CHECK_TRUE(NearVec3(box.min, glm::vec3(1.0f, 2.0f, 3.0f), 1e-6f), "Expand(invalid) corrupted min");
    CHECK_TRUE(NearVec3(box.max, glm::vec3(1.0f, 2.0f, 3.0f), 1e-6f), "Expand(invalid) corrupted max");
    box.Reset();
    CHECK_TRUE(!box.IsValid(), "Reset() did not invalidate AABB");
    return 0;
}

// ============================================================================
// F9 — Model Loaders & JSON Serializer
// ============================================================================

int Run_F9_T1_01(const CliArgs& args) {
    const fs::path objPath = ResolveFixturesDir(args) / "obj" / "valid_cube.obj";
    CHECK_TRUE(fs::exists(objPath), "Missing fixture obj/valid_cube.obj");

    Scene scene;
    ModelLoadOptions opts;
    opts.loadGPUTextures = false;
    opts.rootTranslation = glm::vec3(1.0f, 2.0f, 3.0f);
    opts.uniformScale = 2.0f;

    const ModelLoadResult res = ModelLoader::LoadObj(scene, objPath, opts);
    CHECK_TRUE(res.success, "LoadObj valid_cube.obj failed: " + res.error);
    CHECK_TRUE(res.createdMeshes.size() == 2u, "Expected 2 submeshes (CubeMatte + CubeEmissive)");
    CHECK_TRUE(res.createdMaterials.size() == 2u, "Expected 2 materials from valid_cube.mtl");

    uint32_t totalTris = 0u;
    for (uint32_t mIdx : res.createdMeshes) {
        totalTris += scene.meshes[mIdx].GetTriangleCount();
        CHECK_TRUE(scene.meshes[mIdx].localBounds.IsValid(), "Submesh localBounds invalid");
    }
    CHECK_TRUE(totalTris == 12u, "Expected 12 triangles in valid_cube.obj");

    bool foundMatte = false;
    bool foundEmissive = false;
    for (uint32_t matIdx : res.createdMaterials) {
        const Material& mat = scene.materials[matIdx];
        if (mat.name == "CubeMatte") {
            foundMatte = true;
            CHECK_TRUE(NearFloat(mat.roughness, 0.85f, 1e-3f), "CubeMatte roughness mismatch");
            CHECK_TRUE(NearFloat(mat.ior, 1.5f, 1e-3f), "CubeMatte ior mismatch");
        } else if (mat.name == "CubeEmissive") {
            foundEmissive = true;
            CHECK_TRUE(mat.IsEmissive() && mat.emissionStrength >= 3.9f, "CubeEmissive not emissive");
        }
    }
    CHECK_TRUE(foundMatte && foundEmissive, "Missing CubeMatte or CubeEmissive");

    CHECK_TRUE(!res.createdEntities.empty(), "No entities created");
    const Entity& root = scene.entities[res.createdEntities[0]];
    CHECK_TRUE(NearVec3(root.transform.GetPosition(), glm::vec3(1.0f, 2.0f, 3.0f), 1e-4f),
               "Root translation not applied");
    CHECK_TRUE(NearVec3(root.transform.GetScale(), glm::vec3(2.0f), 1e-4f),
               "Root uniformScale not applied");
    return 0;
}

int Run_F9_T1_02(const CliArgs& args) {
    const fs::path gltfPath = ResolveFixturesDir(args) / "gltf" / "valid_triangle.gltf";
    CHECK_TRUE(fs::exists(gltfPath), "Missing fixture gltf/valid_triangle.gltf");

    Scene scene;
    ModelLoadOptions opts;
    opts.loadGPUTextures = false;
    const ModelLoadResult res = ModelLoader::LoadModel(scene, gltfPath, opts);
    CHECK_TRUE(res.success, "LoadModel valid_triangle.gltf failed: " + res.error);
    CHECK_TRUE(res.createdMeshes.size() == 1u, "Expected 1 mesh from valid_triangle.gltf");
    CHECK_TRUE(scene.meshes[res.createdMeshes[0]].GetTriangleCount() == 1u, "Expected 1 triangle");
    CHECK_TRUE(res.createdMaterials.size() >= 1u, "Expected PBR material from glTF");

    const Material& mat = scene.materials[res.createdMaterials[0]];
    CHECK_TRUE(mat.name == "GltfGold", "glTF material name mismatch");
    CHECK_TRUE(NearVec3(mat.albedo, glm::vec3(0.9f, 0.7f, 0.2f), 1e-3f), "glTF baseColor mismatch");
    CHECK_TRUE(NearFloat(mat.metallic, 0.85f, 1e-3f), "glTF metallic mismatch");
    CHECK_TRUE(NearFloat(mat.roughness, 0.25f, 1e-3f), "glTF roughness mismatch");
    CHECK_TRUE((mat.flags & MaterialFlags::DoubleSided) != 0u, "glTF doubleSided flag missing");

    CHECK_TRUE(!res.createdEntities.empty(), "No glTF entity created");
    bool foundNode = false;
    for (uint32_t eIdx : res.createdEntities) {
        if (scene.entities[eIdx].name == "TriangleNode") {
            foundNode = true;
            CHECK_TRUE(NearVec3(scene.entities[eIdx].transform.GetPosition(), glm::vec3(1.0f, 0.5f, -0.5f), 1e-4f),
                       "glTF node translation mismatch");
            CHECK_TRUE(NearVec3(scene.entities[eIdx].transform.GetScale(), glm::vec3(2.0f), 1e-4f),
                       "glTF node scale mismatch");
        }
    }
    CHECK_TRUE(foundNode, "TriangleNode entity missing");
    return 0;
}

int Run_F9_T1_03(const CliArgs& args) {
    TempDirGuard tmp{ MakeTempDir(args, "f9_t1_03"), args.outDir.empty() };
    const fs::path jsonPath = tmp.dir / "roundtrip_scene.json";

    Scene src;
    src.camera.SetPosition(glm::vec3(1.5f, 2.5f, 6.0f));
    src.camera.SetYawPitch(-75.0f, -15.0f);
    src.camera.SetFovDegrees(55.0f);
    src.camera.SetNearFar(0.1f, 200.0f);

    src.environment.type = EnvironmentType::ProceduralSky;
    src.environment.skyZenithColor = glm::vec3(0.2f, 0.4f, 0.8f);
    src.environment.skyHorizonColor = glm::vec3(0.8f, 0.7f, 0.6f);
    src.environment.intensity = 1.3f;

    Material m0;
    m0.name = "Glass";
    m0.albedo = glm::vec3(0.9f, 0.95f, 1.0f);
    m0.ior = 1.52f;
    m0.transmission = 1.0f;
    m0.absorptionDensity = 0.25f;
    const uint32_t m0Idx = src.AddMaterial(std::move(m0));

    Material m1;
    m1.name = "Emitter";
    m1.emissionColor = glm::vec3(1.0f, 0.8f, 0.4f);
    m1.emissionStrength = 6.0f;
    const uint32_t m1Idx = src.AddMaterial(std::move(m1));

    const uint32_t mesh0 = src.AddMesh(Mesh::CreateUVSphere(0.4f, 10u, 16u, "SphereA"));
    Mesh tri;
    tri.name = "InlineTri";
    tri.vertices = {
        Vertex{ glm::vec3(-1, 0, 0), glm::vec3(0, 1, 0), glm::vec2(0, 0) },
        Vertex{ glm::vec3( 1, 0, 0), glm::vec3(0, 1, 0), glm::vec2(1, 0) },
        Vertex{ glm::vec3( 0, 0, -1), glm::vec3(0, 1, 0), glm::vec2(0.5f, 1) },
    };
    tri.indices = { 0u, 1u, 2u };
    tri.ComputeBounds();
    const uint32_t mesh1 = src.AddMesh(std::move(tri));

    const uint32_t e0 = src.CreateEntity("Parent", static_cast<int32_t>(mesh0), static_cast<int32_t>(m0Idx));
    src.entities[e0].transform.SetPosition(glm::vec3(2.0f, 1.0f, -1.0f));
    src.entities[e0].transform.SetEulerDegrees(glm::vec3(0.0f, 45.0f, 0.0f));
    const uint32_t e1 = src.CreateEntity("Child", static_cast<int32_t>(mesh1), static_cast<int32_t>(m1Idx));
    src.entities[e1].transform.SetPosition(glm::vec3(0.0f, 2.0f, 0.0f));
    src.entities[e1].transform.SetScale(glm::vec3(1.5f, 0.5f, 1.0f));
    CHECK_TRUE(src.SetEntityParent(e1, static_cast<int32_t>(e0)), "SetEntityParent failed");
    src.UpdateTransforms();

    const SerializeResult saveRes = SceneSerializer::SaveToFile(src, jsonPath);
    CHECK_TRUE(saveRes.success && fs::exists(jsonPath), "SaveToFile failed: " + saveRes.error);

    Scene dst;
    const SerializeResult loadRes = SceneSerializer::LoadFromFile(dst, jsonPath);
    CHECK_TRUE(loadRes.success, "LoadFromFile failed: " + loadRes.error);

    CHECK_TRUE(NearVec3(dst.camera.GetPosition(), src.camera.GetPosition(), 1e-4f), "Camera pos mismatch");
    CHECK_TRUE(NearFloat(dst.camera.GetFovDegrees(), 55.0f, 1e-4f), "Camera FOV mismatch");
    CHECK_TRUE(dst.environment.type == src.environment.type, "Environment type mismatch");
    CHECK_TRUE(NearFloat(dst.environment.intensity, 1.3f, 1e-4f), "Environment intensity mismatch");
    CHECK_TRUE(dst.materials.size() == 2u && dst.meshes.size() == 2u && dst.entities.size() == 2u,
               "Entity/mesh/material count mismatch");
    CHECK_TRUE(NearFloat(dst.materials[0].absorptionDensity, 0.25f, 1e-4f), "absorptionDensity mismatch");
    CHECK_TRUE(NearFloat(dst.materials[1].emissionStrength, 6.0f, 1e-4f), "emissionStrength mismatch");
    CHECK_TRUE(dst.entities[1].parentIndex == 0, "Child parentIndex lost in round-trip");
    CHECK_TRUE(NearMat4(dst.entities[1].transform.GetWorldMatrix(), src.entities[1].transform.GetWorldMatrix(), 1e-4f),
               "Child world matrix mismatch after round-trip");
    return 0;
}

int Run_F9_T1_04(const CliArgs& args) {
    const fs::path sceneJson = ResolveFixturesDir(args) / "scenes" / "valid_scene.json";
    CHECK_TRUE(fs::exists(sceneJson), "Missing fixture scenes/valid_scene.json");

    Scene scene;
    const SerializeResult res = SceneSerializer::LoadFromFile(scene, sceneJson);
    CHECK_TRUE(res.success, "LoadFromFile valid_scene.json failed: " + res.error);
    CHECK_TRUE(scene.materials.size() == 3u, "Expected 3 materials in valid_scene.json");
    CHECK_TRUE(scene.meshes.size() == 2u, "Expected 2 meshes in valid_scene.json");
    CHECK_TRUE(scene.entities.size() == 2u, "Expected 2 entities in valid_scene.json");
    CHECK_TRUE(!scene.meshes[0].vertices.empty() && !scene.meshes[1].vertices.empty(), "Loaded meshes empty");
    CHECK_TRUE(scene.entities[1].parentIndex == 0, "ChildSphere parentIndex != 0");

    const glm::vec3 childWorld = glm::vec3(scene.entities[1].transform.GetWorldMatrix()[3]);
    CHECK_TRUE(NearVec3(childWorld, glm::vec3(0.0f, 1.5f, 0.0f), 1e-4f),
               "ChildSphere world translation mismatch");
    return 0;
}

int Run_F9_T1_05(const CliArgs& args) {
    auto win = CreateHiddenGL46Window("E2E_F9_T1_05");
    CHECK_TRUE(win.has_value(), "GL window failed");

    const fs::path pngPath = ResolveFixturesDir(args) / "textures" / "checker_4x4.png";
    CHECK_TRUE(fs::exists(pngPath), "Missing fixture textures/checker_4x4.png");

    auto tex = ModelLoader::LoadTextureSafe(pngPath, true, true, TextureFilter::Nearest);
    CHECK_TRUE(tex.has_value() && tex->IsValid(), "LoadTextureSafe failed on checker_4x4.png");
    CHECK_TRUE(tex->GetWidth() == 4u && tex->GetHeight() == 4u, "Texture dimensions != 4x4");
    tex.reset();
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F9_T1_05"), "GL state dirty after LoadTextureSafe");

    Scene s;
    BuiltinScenes::LoadCornellBox(s);
    const std::string jsonStr = SceneSerializer::SerializeToString(s);
    CHECK_TRUE(!jsonStr.empty(), "SerializeToString returned empty");
    Scene s2;
    const SerializeResult res = SceneSerializer::DeserializeFromString(s2, jsonStr);
    CHECK_TRUE(res.success && s2.entities.size() == s.entities.size(),
               "DeserializeFromString round-trip failed: " + res.error);
    return 0;
}

int Run_F9_T2_01(const CliArgs& args) {
    TempDirGuard tmp{ MakeTempDir(args, "f9_t2_01"), args.outDir.empty() };
    const fs::path badExtPath = tmp.dir / "bad_model.xyz";
    const fs::path glbPath = tmp.dir / "unsupported.glb";
    {
        std::ofstream f1(badExtPath);
        f1 << "dummy";
        std::ofstream f2(glbPath);
        f2 << "glTF";
    }

    Scene scene;
    scene.CreateEntity("Sentinel");

    const auto r1 = ModelLoader::LoadObj(scene, tmp.dir / "nonexistent.obj");
    CHECK_TRUE(!r1.success && !r1.error.empty(), "Missing OBJ must fail cleanly");

    const auto r2 = ModelLoader::LoadGltf(scene, tmp.dir / "nonexistent.gltf");
    CHECK_TRUE(!r2.success && !r2.error.empty(), "Missing glTF must fail cleanly");

    const auto r3 = ModelLoader::LoadModel(scene, badExtPath);
    CHECK_TRUE(!r3.success && !r3.error.empty(), "Unsupported extension .xyz must fail cleanly");

    const auto r4 = ModelLoader::LoadModel(scene, glbPath);
    CHECK_TRUE(!r4.success && !r4.error.empty(), "Unsupported .glb must fail cleanly");

    CHECK_TRUE(scene.entities.size() == 1u && scene.entities[0].name == "Sentinel",
               "Failed model loads mutated existing scene");
    return 0;
}

int Run_F9_T2_02(const CliArgs& args) {
    const fs::path objPath = ResolveFixturesDir(args) / "obj" / "missing_mtl_ref.obj";
    CHECK_TRUE(fs::exists(objPath), "Missing fixture obj/missing_mtl_ref.obj");

    Scene scene;
    const ModelLoadResult res = ModelLoader::LoadObj(scene, objPath);
    CHECK_TRUE(res.success, "LoadObj missing_mtl_ref.obj should recover with fallback material");
    CHECK_TRUE(res.createdMeshes.size() == 1u && scene.meshes[res.createdMeshes[0]].GetTriangleCount() == 1u,
               "Expected 1 valid triangle mesh");
    CHECK_TRUE(res.createdMaterials.size() == 1u, "Expected 1 fallback material");
    return 0;
}

int Run_F9_T2_03(const CliArgs& args) {
    const fs::path badObj = ResolveFixturesDir(args) / "obj" / "corrupt_malformed.obj";
    const fs::path badGltf = ResolveFixturesDir(args) / "gltf" / "corrupt_invalid.gltf";
    CHECK_TRUE(fs::exists(badObj) && fs::exists(badGltf), "Missing corrupt fixtures");

    Scene s1;
    const auto rObj = ModelLoader::LoadObj(s1, badObj);
    CHECK_TRUE(!rObj.success && !rObj.error.empty(), "corrupt_malformed.obj should fail cleanly");

    Scene s2;
    const auto rGltf = ModelLoader::LoadGltf(s2, badGltf);
    CHECK_TRUE(!rGltf.success && !rGltf.error.empty(), "corrupt_invalid.gltf should fail cleanly");
    return 0;
}

int Run_F9_T2_04(const CliArgs& args) {
    const fs::path scenesDir = ResolveFixturesDir(args) / "scenes";
    const std::vector<fs::path> badFiles = {
        scenesDir / "corrupt_syntax.json",
        scenesDir / "invalid_cycle.json",
        scenesDir / "invalid_oob_indices.json",
    };

    Scene scene;
    scene.AddMaterial(Material{});
    scene.AddMesh(Mesh::CreateUVSphere(0.2f, 6u, 8u));
    scene.CreateEntity("PreservedSentinel", 0, 0);

    for (const auto& p : badFiles) {
        CHECK_TRUE(fs::exists(p), "Missing bad scene fixture: " + p.string());
        const SerializeResult res = SceneSerializer::LoadFromFile(scene, p);
        CHECK_TRUE(!res.success && !res.error.empty(), "Expected failure loading " + p.filename().string());
        CHECK_TRUE(scene.entities.size() == 1u && scene.entities[0].name == "PreservedSentinel" &&
                   scene.materials.size() == 1u && scene.meshes.size() == 1u,
                   "Failed LoadFromFile mutated caller scene on " + p.filename().string());
    }
    return 0;
}

int Run_F9_T2_05(const CliArgs& args) {
    TempDirGuard tmp{ MakeTempDir(args, "f9_t2_05"), args.outDir.empty() };

    Scene scene;
    const auto rLoad = SceneSerializer::LoadFromFile(scene, tmp.dir / "does_not_exist.json");
    CHECK_TRUE(!rLoad.success && !rLoad.error.empty(), "Missing JSON must fail cleanly");

    // Create a regular file as parent path so SaveToFile cannot create/open child file
    const fs::path fileBlocker = tmp.dir / "regular_file_blocker";
    {
        std::ofstream f(fileBlocker);
        f << "blocker";
    }
    const auto rSave = SceneSerializer::SaveToFile(scene, fileBlocker / "impossible_scene.json");
    CHECK_TRUE(!rSave.success && !rSave.error.empty(), "SaveToFile under file blocker must fail cleanly");

    auto win = CreateHiddenGL46Window("E2E_F9_T2_05");
    CHECK_TRUE(win.has_value(), "GL window failed");
    auto missingTex = ModelLoader::LoadTextureSafe(tmp.dir / "missing.png", true);
    CHECK_TRUE(!missingTex.has_value(), "LoadTextureSafe on missing PNG must return std::nullopt");
    CHECK_TRUE(GLCheck::VerifyCleanGLState("F9_T2_05"), "GL state dirty");
    return 0;
}

// ============================================================================
// F10 — Built-in Showcase Scenes
// ============================================================================

const Entity* FindEntityByName(const Scene& s, const std::string& name) {
    for (const auto& e : s.entities) {
        if (e.name == name) {
            return &e;
        }
    }
    return nullptr;
}

const Material* FindMaterialByName(const Scene& s, const std::string& name) {
    for (const auto& m : s.materials) {
        if (m.name == name) {
            return &m;
        }
    }
    return nullptr;
}

int Run_F10_T1_01() {
    Scene scene;
    CHECK_TRUE(BuiltinScenes::LoadCornellBox(scene), "LoadCornellBox returned false");
    CHECK_TRUE(scene.entities.size() == 9u, "Expected 9 entities in Cornell Box");

    const char* expectedNames[] = {
        "Floor", "Ceiling", "BackWall", "LeftWall", "RightWall",
        "CeilingLight", "MirrorSphere", "GlassSphere", "RoughDielectricSphere"
    };
    for (const char* name : expectedNames) {
        const Entity* e = FindEntityByName(scene, name);
        CHECK_TRUE(e != nullptr && e->meshIndex >= 0 && e->materialIndex >= 0,
                   std::string("Missing or unlinked Cornell entity: ") + name);
        CHECK_TRUE(IsFiniteMat4(e->transform.GetWorldMatrix()), "Non-finite transform in Cornell Box");
    }
    CHECK_TRUE(scene.IsGeometryDirty() && scene.IsMaterialsDirty() && scene.IsEnvironmentDirty(),
               "Cornell Box did not mark dirty flags");
    return 0;
}

int Run_F10_T1_02() {
    Scene scene;
    CHECK_TRUE(BuiltinScenes::LoadCornellBox(scene), "LoadCornellBox returned false");

    const Material* mirror = FindMaterialByName(scene, "Cornell_MirrorSphere");
    const Material* glass = FindMaterialByName(scene, "Cornell_GlassSphere");
    const Material* rough = FindMaterialByName(scene, "Cornell_RoughDielectricSphere");
    const Material* light = FindMaterialByName(scene, "Cornell_CeilingLight");
    const Material* red = FindMaterialByName(scene, "Cornell_RedWall");
    const Material* green = FindMaterialByName(scene, "Cornell_GreenWall");

    CHECK_TRUE(mirror && glass && rough && light && red && green, "Missing Cornell material");
    CHECK_TRUE(mirror->metallic >= 0.99f && mirror->roughness <= 0.02f, "Mirror sphere material mismatch");
    CHECK_TRUE(NearFloat(glass->ior, 1.5f, 1e-4f) && NearFloat(glass->transmission, 1.0f, 1e-4f) &&
               glass->absorptionDensity > 0.0f, "Glass sphere material mismatch");
    CHECK_TRUE(NearFloat(rough->metallic, 0.0f, 1e-4f) && NearFloat(rough->roughness, 0.45f, 1e-2f),
               "Rough dielectric material mismatch");
    CHECK_TRUE(light->IsEmissive() && light->emissionStrength >= 10.0f, "CeilingLight not emissive");
    CHECK_TRUE(red->albedo.r > red->albedo.g * 2.0f, "Red wall albedo mismatch");
    CHECK_TRUE(green->albedo.g > green->albedo.r * 2.0f, "Green wall albedo mismatch");
    CHECK_TRUE(scene.environment.type == EnvironmentType::SolidColor &&
               NearFloat(scene.environment.intensity, 0.0f, 1e-5f), "Cornell env mismatch");
    return 0;
}

int Run_F10_T1_03(const CliArgs& args) {
    const fs::path assetsRoot = ResolveAssetsDir(args);
    Scene scene;
    CHECK_TRUE(BuiltinScenes::LoadPBRShowcase(scene, assetsRoot),
               "LoadPBRShowcase failed from " + assetsRoot.string());
    CHECK_TRUE(scene.entities.size() >= 5u && scene.meshes.size() >= 5u,
               "PBR Showcase entity/mesh count too low");

    int emissiveCount = 0;
    for (const auto& mat : scene.materials) {
        if (mat.IsEmissive()) {
            ++emissiveCount;
        }
    }
    CHECK_TRUE(emissiveCount >= 2, "PBR Showcase expected >= 2 emissive light materials");
    CHECK_TRUE(scene.environment.type == EnvironmentType::ProceduralSky &&
               scene.environment.intensity > 0.0f, "PBR Showcase env must be ProceduralSky with intensity > 0");
    return 0;
}

int Run_F10_T1_05(const CliArgs& args) {
    TempDirGuard tmp{ MakeTempDir(args, "f10_t1_05"), args.outDir.empty() };
    const fs::path assetsRoot = ResolveAssetsDir(args);

    for (int mode = 0; mode < 2; ++mode) {
        Scene s;
        if (mode == 0) {
            CHECK_TRUE(BuiltinScenes::LoadCornellBox(s), "LoadCornellBox failed");
        } else {
            CHECK_TRUE(BuiltinScenes::LoadPBRShowcase(s, assetsRoot), "LoadPBRShowcase failed");
        }

        CHECK_TRUE(s.camera.IsDirty(), "Showcase camera must start dirty");
        CHECK_TRUE(IsFiniteMat4(s.camera.GetView()) && IsFiniteMat4(s.camera.GetProjection()),
                   "Non-finite showcase camera matrices");
        for (const Mesh& mesh : s.meshes) {
            CHECK_TRUE(!mesh.vertices.empty() && !mesh.indices.empty() && mesh.localBounds.IsValid(),
                       "Showcase mesh invalid: " + mesh.name);
        }

        const fs::path outJson = tmp.dir / (mode == 0 ? "cornell.json" : "pbr_showcase.json");
        const auto saveRes = SceneSerializer::SaveToFile(s, outJson);
        CHECK_TRUE(saveRes.success, "SaveToFile showcase failed: " + saveRes.error);

        Scene reloaded;
        const auto loadRes = SceneSerializer::LoadFromFile(reloaded, outJson);
        CHECK_TRUE(loadRes.success, "LoadFromFile showcase failed: " + loadRes.error);
        CHECK_TRUE(reloaded.entities.size() == s.entities.size() &&
                   reloaded.meshes.size() == s.meshes.size() &&
                   reloaded.materials.size() == s.materials.size(),
                   "Showcase JSON round-trip count mismatch");
    }
    return 0;
}

int Run_F10_T2_01() {
    Scene scene;
    scene.CreateEntity("PreservedEntity");
    const bool ok = BuiltinScenes::LoadPBRShowcase(scene, "/nonexistent/assets/dir_xyz_999");
    CHECK_TRUE(!ok, "LoadPBRShowcase with nonexistent dir must return false");
    CHECK_TRUE(scene.entities.size() == 1u && scene.entities[0].name == "PreservedEntity",
               "Failed LoadPBRShowcase mutated scene");
    return 0;
}

int Run_F10_T2_02(const CliArgs& args) {
    TempDirGuard tmp{ MakeTempDir(args, "f10_t2_02"), args.outDir.empty() };
    const fs::path srcModels = ResolveAssetsDir(args) / "models";
    CHECK_TRUE(fs::exists(srcModels), "Missing repo assets/models");

    const fs::path partialAssets = tmp.dir / "partial_assets";
    const fs::path partialModels = partialAssets / "models";
    fs::create_directories(partialModels);

    // Copy 4 of 5 models, omitting showcase_lights.obj
    const char* partialFiles[] = {
        "showcase_pedestal.obj", "showcase_pedestal.mtl",
        "showcase_torus.obj", "showcase_torus.mtl",
        "showcase_chalice.obj", "showcase_chalice.mtl",
        "showcase_gear.obj", "showcase_gear.mtl"
    };
    for (const char* f : partialFiles) {
        fs::copy_file(srcModels / f, partialModels / f, fs::copy_options::overwrite_existing);
    }

    Scene scene;
    scene.CreateEntity("Sentinel");
    CHECK_TRUE(!BuiltinScenes::LoadPBRShowcase(scene, partialAssets),
               "Partial models dir missing showcase_lights.obj must return false");
    CHECK_TRUE(scene.entities.size() == 1u && scene.entities[0].name == "Sentinel",
               "Partial failure mutated scene");

    // Now write corrupt showcase_lights.obj
    {
        std::ofstream corrupt(partialModels / "showcase_lights.obj");
        corrupt << "v bad nan 0\nf 999/1/1 1000/1/1 1001/1/1\n";
    }
    CHECK_TRUE(!BuiltinScenes::LoadPBRShowcase(scene, partialAssets),
               "Corrupt showcase_lights.obj must return false");
    CHECK_TRUE(scene.entities.size() == 1u && scene.entities[0].name == "Sentinel",
               "Corrupt asset failure mutated scene");
    return 0;
}

int Run_F10_T2_03(const CliArgs& args) {
    const fs::path assetsRoot = ResolveAssetsDir(args);
    Scene scene;

    CHECK_TRUE(BuiltinScenes::LoadCornellBox(scene), "Initial Cornell failed");
    const size_t cEnt = scene.entities.size();
    const size_t cMesh = scene.meshes.size();
    const size_t cMat = scene.materials.size();

    CHECK_TRUE(BuiltinScenes::LoadPBRShowcase(scene, assetsRoot), "Switch to PBRShowcase failed");
    CHECK_TRUE(scene.entities.size() != cEnt || scene.meshes.size() != cMesh, "Switch did not change scene");

    CHECK_TRUE(BuiltinScenes::LoadCornellBox(scene), "Switch back to Cornell failed");
    CHECK_TRUE(scene.entities.size() == cEnt && scene.meshes.size() == cMesh && scene.materials.size() == cMat,
               "Repeated switching leaked stale entities/meshes/materials");
    CHECK_TRUE(scene.IsGeometryDirty() && scene.IsMaterialsDirty(), "Dirty flags not set on switch");
    return 0;
}

int Run_F10_T2_04() {
    Scene scene;
    for (int i = 0; i < 5; ++i) {
        scene.AddMaterial(Material{});
        scene.AddMesh(Mesh::CreateUVSphere(0.1f, 6u, 8u));
        scene.CreateEntity("Dirty_" + std::to_string(i), i, i);
    }
    scene.ClearGeometryDirty();
    scene.ClearMaterialsDirty();

    CHECK_TRUE(BuiltinScenes::LoadCornellBox(scene), "LoadCornellBox into dirty scene failed");
    CHECK_TRUE(scene.entities.size() == 9u && scene.materials.size() == 7u,
               "Prior entities/materials were not cleared");
    CHECK_TRUE(IsFiniteMat4(scene.camera.GetView()) && IsFiniteMat4(scene.camera.GetProjection()),
               "Non-finite camera after load");
    CHECK_TRUE(scene.camera.GetAspectRatio() > 0.1f && std::isfinite(scene.camera.GetAspectRatio()),
               "Invalid aspect ratio");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const CliArgs args = ParseArgs(argc, argv);
    if (args.caseId.empty()) {
        std::cerr << "Usage: scene_contract_test --case <TEST_ID>\n";
        return 2;
    }

    Logger::SetMinLevel(LogLevel::Warn);

    if (args.caseId == "F6_T1_01") return Run_F6_T1_01();
    if (args.caseId == "F6_T1_02") return Run_F6_T1_02();
    if (args.caseId == "F6_T1_03") return Run_F6_T1_03();
    if (args.caseId == "F6_T1_04") return Run_F6_T1_04();
    if (args.caseId == "F6_T1_05") return Run_F6_T1_05();
    if (args.caseId == "F6_T2_01") return Run_F6_T2_01();
    if (args.caseId == "F6_T2_02") return Run_F6_T2_02();
    if (args.caseId == "F6_T2_03") return Run_F6_T2_03();
    if (args.caseId == "F6_T2_04") return Run_F6_T2_04();
    if (args.caseId == "F6_T2_05") return Run_F6_T2_05(args);

    if (args.caseId == "F7_T1_01") return Run_F7_T1_01();
    if (args.caseId == "F7_T1_02") return Run_F7_T1_02();
    if (args.caseId == "F7_T1_03") return Run_F7_T1_03();
    if (args.caseId == "F7_T1_04") return Run_F7_T1_04();
    if (args.caseId == "F7_T1_05") return Run_F7_T1_05();
    if (args.caseId == "F7_T2_01") return Run_F7_T2_01();
    if (args.caseId == "F7_T2_02") return Run_F7_T2_02();
    if (args.caseId == "F7_T2_03") return Run_F7_T2_03();
    if (args.caseId == "F7_T2_04") return Run_F7_T2_04();
    if (args.caseId == "F7_T2_05") return Run_F7_T2_05();

    if (args.caseId == "F8_T1_01") return Run_F8_T1_01();
    if (args.caseId == "F8_T1_02") return Run_F8_T1_02();
    if (args.caseId == "F8_T1_03") return Run_F8_T1_03();
    if (args.caseId == "F8_T1_04") return Run_F8_T1_04();
    if (args.caseId == "F8_T1_05") return Run_F8_T1_05();
    if (args.caseId == "F8_T2_01") return Run_F8_T2_01();
    if (args.caseId == "F8_T2_02") return Run_F8_T2_02();
    if (args.caseId == "F8_T2_03") return Run_F8_T2_03();
    if (args.caseId == "F8_T2_04") return Run_F8_T2_04();
    if (args.caseId == "F8_T2_05") return Run_F8_T2_05();

    if (args.caseId == "F9_T1_01") return Run_F9_T1_01(args);
    if (args.caseId == "F9_T1_02") return Run_F9_T1_02(args);
    if (args.caseId == "F9_T1_03") return Run_F9_T1_03(args);
    if (args.caseId == "F9_T1_04") return Run_F9_T1_04(args);
    if (args.caseId == "F9_T1_05") return Run_F9_T1_05(args);
    if (args.caseId == "F9_T2_01") return Run_F9_T2_01(args);
    if (args.caseId == "F9_T2_02") return Run_F9_T2_02(args);
    if (args.caseId == "F9_T2_03") return Run_F9_T2_03(args);
    if (args.caseId == "F9_T2_04") return Run_F9_T2_04(args);
    if (args.caseId == "F9_T2_05") return Run_F9_T2_05(args);

    if (args.caseId == "F10_T1_01") return Run_F10_T1_01();
    if (args.caseId == "F10_T1_02") return Run_F10_T1_02();
    if (args.caseId == "F10_T1_03") return Run_F10_T1_03(args);
    if (args.caseId == "F10_T1_05") return Run_F10_T1_05(args);
    if (args.caseId == "F10_T2_01") return Run_F10_T2_01();
    if (args.caseId == "F10_T2_02") return Run_F10_T2_02(args);
    if (args.caseId == "F10_T2_03") return Run_F10_T2_03(args);
    if (args.caseId == "F10_T2_04") return Run_F10_T2_04();

    std::cerr << "Unknown --case: " << args.caseId << "\n";
    return 2;
}
