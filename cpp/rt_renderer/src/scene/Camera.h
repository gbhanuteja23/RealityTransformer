#pragma once

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include <cstdint>

namespace RealityTransformer {

class Camera {
public:
    Camera() = default;

    void SetViewportSize(uint32_t width, uint32_t height) noexcept;
    bool UpdateFromInput(float deltaTime, bool captureMouseLook = true);

    void SetPosition(const glm::vec3& position) noexcept;
    void SetYawPitch(float yawDegrees, float pitchDegrees) noexcept;
    void LookAt(const glm::vec3& position, const glm::vec3& target) noexcept;
    void SetFovDegrees(float fovDegrees) noexcept;
    void SetNearFar(float nearPlane, float farPlane) noexcept;
    void SetMoveSpeed(float moveSpeed) noexcept;
    void SetBoostMultiplier(float boostMultiplier) noexcept;
    void SetMouseSensitivity(float sensitivity) noexcept;

    const glm::mat4& GetView() const noexcept;
    const glm::mat4& GetProjection() const noexcept;
    const glm::mat4& GetInvView() const noexcept;
    const glm::mat4& GetInvProjection() const noexcept;

    const glm::vec3& GetPosition() const noexcept { return m_Position; }
    const glm::vec3& GetForward() const noexcept;
    const glm::vec3& GetRight() const noexcept;
    const glm::vec3& GetUp() const noexcept;

    float GetYawDegrees() const noexcept { return m_YawDegrees; }
    float GetPitchDegrees() const noexcept { return m_PitchDegrees; }
    float GetFovDegrees() const noexcept { return m_FovDegrees; }
    float GetNearPlane() const noexcept { return m_NearPlane; }
    float GetFarPlane() const noexcept { return m_FarPlane; }
    float GetAspectRatio() const noexcept { return m_AspectRatio; }
    float GetMoveSpeed() const noexcept { return m_MoveSpeed; }
    float GetBoostMultiplier() const noexcept { return m_BoostMultiplier; }
    float GetMouseSensitivity() const noexcept { return m_MouseSensitivity; }
    uint32_t GetViewportWidth() const noexcept { return m_ViewportWidth; }
    uint32_t GetViewportHeight() const noexcept { return m_ViewportHeight; }

    bool IsDirty() const noexcept { return m_Dirty; }
    void MarkDirty() noexcept { m_Dirty = true; }
    bool ConsumeDirtyFlag() noexcept {
        const bool wasDirty = m_Dirty;
        m_Dirty = false;
        return wasDirty;
    }

private:
    void UpdateMatricesIfNeeded() const noexcept;

    glm::vec3 m_Position{ 0.0f, 1.0f, 4.0f };
    float m_YawDegrees = -90.0f;
    float m_PitchDegrees = 0.0f;
    float m_FovDegrees = 45.0f;
    float m_NearPlane = 0.05f;
    float m_FarPlane = 1000.0f;

    float m_MoveSpeed = 3.5f;
    float m_BoostMultiplier = 3.0f;
    float m_MouseSensitivity = 0.06f;

    uint32_t m_ViewportWidth = 1280;
    uint32_t m_ViewportHeight = 720;
    float m_AspectRatio = 1280.0f / 720.0f;

    bool m_Dirty = true;
    mutable bool m_MatricesDirty = true;

    mutable glm::vec3 m_Forward{ 0.0f, 0.0f, -1.0f };
    mutable glm::vec3 m_Right{ 1.0f, 0.0f, 0.0f };
    mutable glm::vec3 m_Up{ 0.0f, 1.0f, 0.0f };
    mutable glm::mat4 m_View{ 1.0f };
    mutable glm::mat4 m_Projection{ 1.0f };
    mutable glm::mat4 m_InvView{ 1.0f };
    mutable glm::mat4 m_InvProjection{ 1.0f };
};

} // namespace RealityTransformer
