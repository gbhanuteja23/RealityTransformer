#include "TestHarness.h"
#include "core/Input.h"
#include "scene/Camera.h"
#include "scene/Scene.h"
#include "scene/Transform.h"

#include <GLFW/glfw3.h>
#include <glm/gtc/matrix_transform.hpp>

#include <cmath>

using namespace RealityTransformer;

namespace {

bool NearlyEqual(float a, float b, float eps = 1e-4f) {
    return std::abs(a - b) <= eps;
}

bool Mat4NearlyEqual(const glm::mat4& a, const glm::mat4& b, float eps = 1e-4f) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            if (!NearlyEqual(a[c][r], b[c][r], eps)) {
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

} // namespace

RT_TEST_CASE(Transform_HierarchyCompositionAndDirtyCache) {
    Scene scene;
    const uint32_t root = scene.CreateEntity("Root");
    const uint32_t child = scene.CreateEntity("Child");
    const uint32_t grandchild = scene.CreateEntity("Grandchild");

    RT_EXPECT_TRUE(scene.SetEntityParent(child, static_cast<int32_t>(root)));
    RT_EXPECT_TRUE(scene.SetEntityParent(grandchild, static_cast<int32_t>(child)));

    // Reject self-parent and cycle
    RT_EXPECT_FALSE(scene.SetEntityParent(root, static_cast<int32_t>(root)));
    RT_EXPECT_FALSE(scene.SetEntityParent(root, static_cast<int32_t>(grandchild)));

    scene.entities[root].transform.SetPosition(glm::vec3(1.0f, 2.0f, 3.0f));
    scene.entities[root].transform.SetEulerDegrees(glm::vec3(0.0f, 90.0f, 0.0f));
    scene.entities[child].transform.SetPosition(glm::vec3(2.0f, 0.0f, 0.0f));
    scene.entities[grandchild].transform.SetScale(glm::vec3(2.0f, 3.0f, 4.0f));
    scene.entities[grandchild].transform.SetPosition(glm::vec3(0.0f, 1.0f, 0.0f));

    RT_EXPECT_TRUE(scene.UpdateTransforms());
    RT_EXPECT_FALSE(scene.UpdateTransforms());

    // Root rotates +90 deg around Y: local +X becomes -Z.
    // Expected world position of child: (1,2,3) + (0,0,-2) = (1,2,1).
    // Grandchild at local (0,1,0): (1,3,1).
    const glm::mat4& gcWorld = scene.entities[grandchild].transform.GetWorldMatrix();
    const glm::vec3 gcPos(gcWorld[3]);
    RT_EXPECT_TRUE(NearlyEqual(gcPos.x, 1.0f));
    RT_EXPECT_TRUE(NearlyEqual(gcPos.y, 3.0f));
    RT_EXPECT_TRUE(NearlyEqual(gcPos.z, 1.0f));

    // Mutate parent -> child and grandchild world matrices automatically update
    scene.ClearGeometryDirty();
    scene.entities[root].transform.Translate(glm::vec3(5.0f, 0.0f, 0.0f));
    RT_EXPECT_TRUE(scene.UpdateTransforms());
    RT_EXPECT_TRUE(scene.IsGeometryDirty());

    const glm::vec3 gcPos2(scene.entities[grandchild].transform.GetWorldMatrix()[3]);
    RT_EXPECT_TRUE(NearlyEqual(gcPos2.x, 6.0f));
    RT_EXPECT_TRUE(NearlyEqual(gcPos2.y, 3.0f));
    RT_EXPECT_TRUE(NearlyEqual(gcPos2.z, 1.0f));

    // SetFromMatrix round-trip
    Transform fromMat;
    fromMat.SetFromMatrix(gcWorld);
    RT_EXPECT_TRUE(Mat4NearlyEqual(fromMat.GetWorldMatrix(), gcWorld, 1e-3f));
}

RT_TEST_CASE(Transform_NonUniformScaleNormalMatrix) {
    Transform tr;
    tr.SetScale(glm::vec3(2.0f, 1.0f, 1.0f));
    tr.SetEulerDegrees(glm::vec3(0.0f, 0.0f, 25.0f));

    const glm::mat4 world = tr.GetWorldMatrix();
    const glm::mat3 normalMat = tr.GetNormalMatrix();

    // Tangent along (1, -1, 0), normal along (1, 1, 0)/sqrt(2) (dot == 0)
    const glm::vec3 tangent = glm::mat3(world) * glm::vec3(1.0f, -1.0f, 0.0f);
    const glm::vec3 normal = glm::normalize(normalMat * glm::normalize(glm::vec3(1.0f, 1.0f, 0.0f)));
    RT_EXPECT_TRUE(std::abs(glm::dot(tangent, normal)) < 1e-4f);

    // Zero scale must NOT produce NaN or Inf in normalMatrix
    Transform singular;
    singular.SetScale(glm::vec3(0.0f, 0.0f, 0.0f));
    const glm::mat3 safeNormalMat = singular.GetNormalMatrix();
    RT_EXPECT_TRUE(IsFiniteMat3(safeNormalMat));
}

RT_TEST_CASE(Camera_MatricesAndInverseAccuracy) {
    Camera cam;
    cam.SetViewportSize(1280u, 720u);
    cam.LookAt(glm::vec3(0.0f, 2.0f, 5.0f), glm::vec3(0.0f, 0.5f, 0.0f));

    const glm::mat4& view = cam.GetView();
    const glm::mat4& proj = cam.GetProjection();
    const glm::mat4& invView = cam.GetInvView();
    const glm::mat4& invProj = cam.GetInvProjection();

    RT_EXPECT_TRUE(Mat4NearlyEqual(invView * view, glm::mat4(1.0f), 1e-4f));
    RT_EXPECT_TRUE(Mat4NearlyEqual(invProj * proj, glm::mat4(1.0f), 1e-4f));
    RT_EXPECT_TRUE(NearlyEqual(cam.GetForward().z, -0.9578f, 1e-2f));
}

RT_TEST_CASE(Camera_ViewportAspectAndZeroGuard) {
    Camera cam;
    RT_EXPECT_TRUE(cam.ConsumeDirtyFlag());
    RT_EXPECT_FALSE(cam.IsDirty());

    cam.SetViewportSize(1600u, 900u);
    RT_EXPECT_TRUE(NearlyEqual(cam.GetAspectRatio(), 16.0f / 9.0f, 1e-5f));
    RT_EXPECT_TRUE(cam.ConsumeDirtyFlag());

    // Idempotent resize must NOT set dirty
    cam.SetViewportSize(1600u, 900u);
    RT_EXPECT_FALSE(cam.IsDirty());

    // Zero dimensions must NOT divide by zero or corrupt matrices
    cam.SetViewportSize(0u, 0u);
    cam.SetViewportSize(0u, 720u);
    cam.SetViewportSize(1280u, 0u);
    RT_EXPECT_FALSE(cam.IsDirty());
    RT_EXPECT_TRUE(std::isfinite(cam.GetAspectRatio()));
    RT_EXPECT_TRUE(IsFiniteMat4(cam.GetProjection()));
    RT_EXPECT_TRUE(IsFiniteMat4(cam.GetInvProjection()));
}

RT_TEST_CASE(Camera_InputMovementAndDirtyFlagInvariance) {
    Input::Init(nullptr);
    Input::BeginFrame();
    Input::SetViewportFocused(true);
    Input::SetViewportHovered(true);

    Camera cam;
    cam.SetPosition(glm::vec3(0.0f, 1.0f, 4.0f));
    cam.SetYawPitch(-90.0f, 0.0f);
    cam.ConsumeDirtyFlag();

    // Idle update leaves dirty false
    RT_EXPECT_FALSE(cam.UpdateFromInput(0.016f, false));
    RT_EXPECT_FALSE(cam.IsDirty());
    RT_EXPECT_FALSE(cam.ConsumeDirtyFlag());

    // WASD + QE movement updates position and marks dirty
    Input::OnKeyEvent(GLFW_KEY_W, GLFW_PRESS);
    RT_EXPECT_TRUE(cam.UpdateFromInput(0.5f, false));
    RT_EXPECT_TRUE(cam.GetPosition().z < 4.0f);
    RT_EXPECT_TRUE(cam.ConsumeDirtyFlag());
    RT_EXPECT_FALSE(cam.IsDirty());
    Input::OnKeyEvent(GLFW_KEY_W, GLFW_RELEASE);

    Input::OnKeyEvent(GLFW_KEY_E, GLFW_PRESS);
    RT_EXPECT_TRUE(cam.UpdateFromInput(0.25f, false));
    RT_EXPECT_TRUE(cam.GetPosition().y > 1.0f);
    RT_EXPECT_TRUE(cam.ConsumeDirtyFlag());
    Input::OnKeyEvent(GLFW_KEY_E, GLFW_RELEASE);

    // Mouse move with RMB up does NOT rotate or dirty camera
    const glm::vec3 fwdBefore = cam.GetForward();
    Input::BeginFrame();
    Input::OnCursorPosEvent(200.0, 200.0); // first move
    Input::OnCursorPosEvent(260.0, 210.0);
    RT_EXPECT_FALSE(cam.UpdateFromInput(0.016f, true));
    RT_EXPECT_FALSE(cam.IsDirty());
    RT_EXPECT_TRUE(NearlyEqual(cam.GetForward().x, fwdBefore.x, 1e-5f));

    // Mouse look with RMB down rotates forward and clamps pitch
    Input::BeginFrame();
    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_PRESS);
    cam.UpdateFromInput(0.016f, true); // enters cursor capture, sets firstMouse = true
    Input::BeginFrame();
    Input::OnCursorPosEvent(260.0, 210.0); // anchor event absorbed by firstMouse guard
    Input::OnCursorPosEvent(360.0, 210.0); // actual +100px mouse look delta
    RT_EXPECT_TRUE(cam.UpdateFromInput(0.016f, true));
    RT_EXPECT_TRUE(cam.ConsumeDirtyFlag());
    RT_EXPECT_TRUE(cam.GetYawDegrees() > -90.0f);

    // Extreme vertical delta clamps pitch cleanly to [-89, 89]
    Input::BeginFrame();
    Input::OnCursorPosEvent(360.0, -5000.0);
    cam.UpdateFromInput(0.016f, true);
    RT_EXPECT_TRUE(cam.GetPitchDegrees() <= 89.0f && cam.GetPitchDegrees() >= -89.0f);
    cam.ConsumeDirtyFlag();
    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_RELEASE);
    cam.UpdateFromInput(0.016f, true);

    // Scroll updates FOV within clamped bounds and marks dirty
    Input::BeginFrame();
    const float fovBefore = cam.GetFovDegrees();
    Input::OnScrollEvent(0.0, 2.0);
    RT_EXPECT_TRUE(cam.UpdateFromInput(0.016f, false));
    RT_EXPECT_TRUE(cam.GetFovDegrees() < fovBefore);
    RT_EXPECT_TRUE(cam.ConsumeDirtyFlag());

    Input::Shutdown();
}

RT_TEST_CASE(RootConstGetter_ChildPropagatedAfterRootGetWorldMatrix) {
    Scene scene;
    const uint32_t root = scene.CreateEntity("Root");
    const uint32_t child = scene.CreateEntity("Child");
    const uint32_t grandchild = scene.CreateEntity("Grandchild");

    RT_EXPECT_TRUE(scene.SetEntityParent(child, static_cast<int32_t>(root)));
    RT_EXPECT_TRUE(scene.SetEntityParent(grandchild, static_cast<int32_t>(child)));

    scene.entities[child].transform.SetPosition(glm::vec3(1.0f, 0.0f, 0.0f));
    scene.entities[grandchild].transform.SetPosition(glm::vec3(0.0f, 2.0f, 0.0f));
    RT_EXPECT_TRUE(scene.UpdateTransforms());
    scene.ClearGeometryDirty();

    // Mutate root and read const GetWorldMatrix() BEFORE Scene::UpdateTransforms()
    scene.entities[root].transform.SetPosition(glm::vec3(50.0f, 0.0f, 0.0f));
    const glm::mat4 rootWorld = scene.entities[root].transform.GetWorldMatrix();
    RT_EXPECT_TRUE(NearlyEqual(rootWorld[3].x, 50.0f));

    RT_EXPECT_TRUE(scene.UpdateTransforms());
    RT_EXPECT_TRUE(scene.IsGeometryDirty());

    const glm::vec3 childPos(scene.entities[child].transform.GetWorldMatrix()[3]);
    const glm::vec3 gcPos(scene.entities[grandchild].transform.GetWorldMatrix()[3]);
    RT_EXPECT_TRUE(NearlyEqual(childPos.x, 51.0f));
    RT_EXPECT_TRUE(NearlyEqual(childPos.y, 0.0f));
    RT_EXPECT_TRUE(NearlyEqual(gcPos.x, 51.0f));
    RT_EXPECT_TRUE(NearlyEqual(gcPos.y, 2.0f));
    RT_EXPECT_FALSE(scene.UpdateTransforms());

    // Same regression check for const GetNormalMatrix() on root
    scene.ClearGeometryDirty();
    scene.entities[root].transform.SetEulerDegrees(glm::vec3(0.0f, 90.0f, 0.0f));
    const glm::mat3 rootNormal = scene.entities[root].transform.GetNormalMatrix();
    RT_EXPECT_TRUE(IsFiniteMat3(rootNormal));

    RT_EXPECT_TRUE(scene.UpdateTransforms());
    RT_EXPECT_TRUE(scene.IsGeometryDirty());
    const glm::vec3 childRotPos(scene.entities[child].transform.GetWorldMatrix()[3]);
    RT_EXPECT_TRUE(NearlyEqual(childRotPos.x, 50.0f));
    RT_EXPECT_TRUE(NearlyEqual(childRotPos.z, -1.0f));
}

RT_TEST_CASE(Camera_SameFrameRMBPressPlusCursorMoveSuppressesJump) {
    Input::Init(nullptr);
    Input::BeginFrame();
    Input::SetViewportFocused(true);
    Input::SetViewportHovered(true);

    Camera cam;
    cam.SetPosition(glm::vec3(0.0f, 1.0f, 4.0f));
    cam.SetYawPitch(-90.0f, 0.0f);
    cam.ConsumeDirtyFlag();

    // Hover cursor movement while RMB is UP
    Input::BeginFrame();
    Input::OnCursorPosEvent(200.0, 200.0);
    Input::OnCursorPosEvent(260.0, 210.0);
    RT_EXPECT_FALSE(cam.UpdateFromInput(0.016f, true));
    RT_EXPECT_FALSE(cam.IsDirty());

    // Same frame: RMB press + large cursor movement must NOT cause a rotation jump
    Input::BeginFrame();
    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_PRESS);
    Input::OnCursorPosEvent(500.0, 410.0);
    RT_EXPECT_FALSE(cam.UpdateFromInput(0.016f, true));
    RT_EXPECT_FALSE(cam.IsDirty());
    RT_EXPECT_TRUE(NearlyEqual(cam.GetYawDegrees(), -90.0f, 1e-5f));
    RT_EXPECT_TRUE(NearlyEqual(cam.GetPitchDegrees(), 0.0f, 1e-5f));

    // Subsequent frame while RMB stays captured applies mouse delta normally
    Input::BeginFrame();
    Input::OnCursorPosEvent(500.0, 410.0);
    Input::OnCursorPosEvent(540.0, 410.0);
    RT_EXPECT_TRUE(cam.UpdateFromInput(0.016f, true));
    RT_EXPECT_TRUE(cam.ConsumeDirtyFlag());
    RT_EXPECT_TRUE(cam.GetYawDegrees() > -90.0f);

    Input::OnMouseButtonEvent(GLFW_MOUSE_BUTTON_RIGHT, GLFW_RELEASE);
    cam.UpdateFromInput(0.016f, true);
    Input::Shutdown();
}
