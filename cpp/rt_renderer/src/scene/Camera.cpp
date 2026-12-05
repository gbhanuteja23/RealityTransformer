#include "scene/Camera.h"

#include "core/Input.h"

#include <GLFW/glfw3.h>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace RealityTransformer {

namespace {
constexpr float kMinPitch = -89.0f;
constexpr float kMaxPitch = 89.0f;
constexpr float kMinFov = 15.0f;
constexpr float kMaxFov = 110.0f;
constexpr float kMinMoveSpeed = 0.25f;
constexpr float kMaxMoveSpeed = 100.0f;
} // namespace

void Camera::SetViewportSize(uint32_t width, uint32_t height) noexcept {
    if (width == 0u || height == 0u) {
        return;
    }
    if (width == m_ViewportWidth && height == m_ViewportHeight) {
        return;
    }

    m_ViewportWidth = width;
    m_ViewportHeight = height;
    m_AspectRatio = static_cast<float>(width) / static_cast<float>(height);
    m_MatricesDirty = true;
    m_Dirty = true;
}

bool Camera::UpdateFromInput(float deltaTime, bool captureMouseLook) {
    const float dt = (deltaTime > 0.0f) ? deltaTime : 0.0f;
    bool changed = false;

    const bool rightMouseHeld = Input::IsMouseButtonDown(GLFW_MOUSE_BUTTON_RIGHT);
    const bool mouseLookActive = captureMouseLook && rightMouseHeld &&
                                 (Input::IsViewportHovered() || Input::IsCursorCaptured());

    if (mouseLookActive) {
        const bool justCaptured = !Input::IsCursorCaptured();
        if (justCaptured) {
            Input::SetCursorCaptured(true);
        }

        if (!justCaptured) {
            const glm::vec2 rawDelta = Input::GetMouseDelta();
            const glm::vec2 delta{
                std::clamp(rawDelta.x, -120.0f, 120.0f),
                std::clamp(rawDelta.y, -120.0f, 120.0f)
            };
            if (delta.x != 0.0f || delta.y != 0.0f) {
                const float newYaw = m_YawDegrees + delta.x * m_MouseSensitivity;
                const float newPitch = std::clamp(m_PitchDegrees - delta.y * m_MouseSensitivity, kMinPitch, kMaxPitch);
                if (newYaw != m_YawDegrees || newPitch != m_PitchDegrees) {
                    m_YawDegrees = newYaw;
                    m_PitchDegrees = newPitch;
                    m_MatricesDirty = true;
                    changed = true;
                }
            }
        }
    } else if (Input::IsCursorCaptured()) {
        Input::SetCursorCaptured(false);
    }

    UpdateMatricesIfNeeded();

    if (dt > 0.0f && (Input::IsViewportFocused() || Input::IsCursorCaptured())) {
        glm::vec3 moveDir(0.0f);
        const glm::vec3 worldUp(0.0f, 1.0f, 0.0f);

        if (Input::IsKeyDown(GLFW_KEY_W)) {
            moveDir += m_Forward;
        }
        if (Input::IsKeyDown(GLFW_KEY_S)) {
            moveDir -= m_Forward;
        }
        if (Input::IsKeyDown(GLFW_KEY_D)) {
            moveDir += m_Right;
        }
        if (Input::IsKeyDown(GLFW_KEY_A)) {
            moveDir -= m_Right;
        }
        if (Input::IsKeyDown(GLFW_KEY_E) || Input::IsKeyDown(GLFW_KEY_SPACE)) {
            moveDir += worldUp;
        }
        if (Input::IsKeyDown(GLFW_KEY_Q) || Input::IsKeyDown(GLFW_KEY_LEFT_CONTROL)) {
            moveDir -= worldUp;
        }

        const float dirLenSq = glm::dot(moveDir, moveDir);
        if (dirLenSq > 1e-8f) {
            float speed = m_MoveSpeed;
            if (Input::IsKeyDown(GLFW_KEY_LEFT_SHIFT)) {
                speed *= m_BoostMultiplier;
            }
            m_Position += glm::normalize(moveDir) * (speed * dt);
            m_MatricesDirty = true;
            changed = true;
        }
    }

    const float scrollY = Input::GetScrollDelta().y;
    if (std::abs(scrollY) > 1e-6f && (Input::IsViewportHovered() || Input::IsCursorCaptured())) {
        if (mouseLookActive) {
            // While flying with RMB held, scroll adjusts camera movement speed without invalidating accumulation.
            m_MoveSpeed = std::clamp(m_MoveSpeed * std::pow(1.15f, scrollY), kMinMoveSpeed, kMaxMoveSpeed);
        } else {
            // Standard viewport scroll zooms FOV and triggers accumulation reset.
            const float newFov = std::clamp(m_FovDegrees - scrollY * 2.0f, kMinFov, kMaxFov);
            if (newFov != m_FovDegrees) {
                m_FovDegrees = newFov;
                m_MatricesDirty = true;
                changed = true;
            }
        }
    }

    if (changed) {
        m_MatricesDirty = true;
        m_Dirty = true;
    }

    return changed;
}

void Camera::SetPosition(const glm::vec3& position) noexcept {
    if (m_Position != position) {
        m_Position = position;
        m_MatricesDirty = true;
        m_Dirty = true;
    }
}

void Camera::SetYawPitch(float yawDegrees, float pitchDegrees) noexcept {
    const float clampedPitch = std::clamp(pitchDegrees, kMinPitch, kMaxPitch);
    if (m_YawDegrees != yawDegrees || m_PitchDegrees != clampedPitch) {
        m_YawDegrees = yawDegrees;
        m_PitchDegrees = clampedPitch;
        m_MatricesDirty = true;
        m_Dirty = true;
    }
}

void Camera::LookAt(const glm::vec3& position, const glm::vec3& target) noexcept {
    const glm::vec3 delta = target - position;
    const float lenSq = glm::dot(delta, delta);
    if (lenSq <= 1e-12f) {
        SetPosition(position);
        return;
    }

    const glm::vec3 dir = glm::normalize(delta);
    const float newPitch = std::clamp(
        glm::degrees(std::asin(std::clamp(dir.y, -1.0f, 1.0f))),
        kMinPitch,
        kMaxPitch);
    const float newYaw = glm::degrees(std::atan2(dir.z, dir.x));

    if (m_Position != position || m_YawDegrees != newYaw || m_PitchDegrees != newPitch) {
        m_Position = position;
        m_YawDegrees = newYaw;
        m_PitchDegrees = newPitch;
        m_MatricesDirty = true;
        m_Dirty = true;
    }
}

void Camera::SetFovDegrees(float fovDegrees) noexcept {
    const float clampedFov = std::clamp(fovDegrees, kMinFov, kMaxFov);
    if (m_FovDegrees != clampedFov) {
        m_FovDegrees = clampedFov;
        m_MatricesDirty = true;
        m_Dirty = true;
    }
}

void Camera::SetNearFar(float nearPlane, float farPlane) noexcept {
    const float safeNear = std::max(nearPlane, 1e-4f);
    const float safeFar = std::max(farPlane, safeNear + 1e-3f);
    if (m_NearPlane != safeNear || m_FarPlane != safeFar) {
        m_NearPlane = safeNear;
        m_FarPlane = safeFar;
        m_MatricesDirty = true;
        m_Dirty = true;
    }
}

void Camera::SetMoveSpeed(float moveSpeed) noexcept {
    m_MoveSpeed = std::clamp(moveSpeed, kMinMoveSpeed, kMaxMoveSpeed);
}

void Camera::SetBoostMultiplier(float boostMultiplier) noexcept {
    m_BoostMultiplier = std::max(boostMultiplier, 1.0f);
}

void Camera::SetMouseSensitivity(float sensitivity) noexcept {
    m_MouseSensitivity = std::clamp(sensitivity, 0.01f, 2.0f);
}

const glm::mat4& Camera::GetView() const noexcept {
    UpdateMatricesIfNeeded();
    return m_View;
}

const glm::mat4& Camera::GetProjection() const noexcept {
    UpdateMatricesIfNeeded();
    return m_Projection;
}

const glm::mat4& Camera::GetInvView() const noexcept {
    UpdateMatricesIfNeeded();
    return m_InvView;
}

const glm::mat4& Camera::GetInvProjection() const noexcept {
    UpdateMatricesIfNeeded();
    return m_InvProjection;
}

const glm::vec3& Camera::GetForward() const noexcept {
    UpdateMatricesIfNeeded();
    return m_Forward;
}

const glm::vec3& Camera::GetRight() const noexcept {
    UpdateMatricesIfNeeded();
    return m_Right;
}

const glm::vec3& Camera::GetUp() const noexcept {
    UpdateMatricesIfNeeded();
    return m_Up;
}

void Camera::UpdateMatricesIfNeeded() const noexcept {
    if (!m_MatricesDirty) {
        return;
    }

    const float yawRad = glm::radians(m_YawDegrees);
    const float pitchRad = glm::radians(m_PitchDegrees);

    m_Forward = glm::normalize(glm::vec3(
        std::cos(yawRad) * std::cos(pitchRad),
        std::sin(pitchRad),
        std::sin(yawRad) * std::cos(pitchRad)));

    const glm::vec3 worldUp(0.0f, 1.0f, 0.0f);
    m_Right = glm::normalize(glm::cross(m_Forward, worldUp));
    m_Up = glm::normalize(glm::cross(m_Right, m_Forward));

    m_View = glm::lookAt(m_Position, m_Position + m_Forward, m_Up);
    m_Projection = glm::perspective(glm::radians(m_FovDegrees), m_AspectRatio, m_NearPlane, m_FarPlane);
    m_InvView = glm::inverse(m_View);
    m_InvProjection = glm::inverse(m_Projection);
    m_MatricesDirty = false;
}

} // namespace RealityTransformer
