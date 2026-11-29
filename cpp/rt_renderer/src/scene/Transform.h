#pragma once

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include <cmath>
#include <cstdint>

namespace RealityTransformer {

class Transform {
public:
    static constexpr int32_t kNoParent = -1;

    Transform() = default;

    void SetPosition(const glm::vec3& position) noexcept {
        if (m_Position != position) {
            m_Position = position;
            MarkDirty();
        }
    }

    void SetRotation(const glm::quat& rotation) noexcept {
        const float lenSq = glm::dot(rotation, rotation);
        const glm::quat normalized = (lenSq > 1e-12f)
            ? glm::normalize(rotation)
            : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        if (m_Rotation != normalized) {
            m_Rotation = normalized;
            MarkDirty();
        }
    }

    void SetEulerDegrees(const glm::vec3& eulerDegrees) noexcept {
        SetRotation(glm::quat(glm::radians(eulerDegrees)));
    }

    void SetScale(const glm::vec3& scale) noexcept {
        if (m_Scale != scale) {
            m_Scale = scale;
            MarkDirty();
        }
    }

    void SetScale(float uniformScale) noexcept {
        SetScale(glm::vec3(uniformScale));
    }

    void Translate(const glm::vec3& delta) noexcept {
        if (delta != glm::vec3(0.0f)) {
            m_Position += delta;
            MarkDirty();
        }
    }

    void Rotate(const glm::quat& deltaRotation) noexcept {
        const float lenSq = glm::dot(deltaRotation, deltaRotation);
        if (lenSq <= 1e-12f) {
            return;
        }
        m_Rotation = glm::normalize(glm::normalize(deltaRotation) * m_Rotation);
        MarkDirty();
    }

    void SetFromMatrix(const glm::mat4& matrix) noexcept {
        m_Position = glm::vec3(matrix[3]);

        glm::vec3 col0 = glm::vec3(matrix[0]);
        glm::vec3 col1 = glm::vec3(matrix[1]);
        glm::vec3 col2 = glm::vec3(matrix[2]);

        float sx = glm::length(col0);
        const float sy = glm::length(col1);
        const float sz = glm::length(col2);

        if (glm::determinant(glm::mat3(col0, col1, col2)) < 0.0f) {
            sx = -sx;
            col0 = -col0;
        }

        m_Scale = glm::vec3(sx, sy, sz);

        constexpr float kEps = 1e-7f;
        if (std::abs(sx) > kEps && std::abs(sy) > kEps && std::abs(sz) > kEps) {
            const glm::mat3 rotMat(
                col0 / std::abs(sx),
                col1 / sy,
                col2 / sz);
            m_Rotation = glm::normalize(glm::quat_cast(rotMat));
        } else {
            m_Rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        }

        MarkDirty();
    }

    void SetParentIndex(int32_t parentIndex) noexcept {
        if (m_ParentIndex != parentIndex) {
            m_ParentIndex = parentIndex;
            m_WorldDirty = true;
            m_ChildrenDirty = true;
        }
    }

    const glm::vec3& GetPosition() const noexcept { return m_Position; }
    const glm::quat& GetRotation() const noexcept { return m_Rotation; }

    glm::vec3 GetEulerDegrees() const noexcept {
        const float lenSq = glm::dot(m_Rotation, m_Rotation);
        const glm::quat q = (lenSq > 1e-12f)
            ? glm::normalize(m_Rotation)
            : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        return glm::degrees(glm::eulerAngles(q));
    }

    const glm::vec3& GetScale() const noexcept { return m_Scale; }
    int32_t GetParentIndex() const noexcept { return m_ParentIndex; }

    void MarkDirty() noexcept {
        m_LocalDirty = true;
        m_WorldDirty = true;
        m_ChildrenDirty = true;
    }

    bool IsDirty() const noexcept {
        return m_LocalDirty || m_WorldDirty;
    }

    bool ConsumeChildrenDirty() const noexcept {
        const bool dirty = m_ChildrenDirty;
        m_ChildrenDirty = false;
        return dirty;
    }

    bool UpdateMatrices(const glm::mat4& parentWorld = glm::mat4(1.0f), bool parentDirty = false) const noexcept {
        const bool localChanged = UpdateLocalMatrixIfNeeded();
        if (!localChanged && !m_WorldDirty && !parentDirty) {
            return false;
        }

        m_WorldMatrix = parentWorld * m_LocalMatrix;

        const glm::mat3 upper3x3(m_WorldMatrix);
        const float det = glm::determinant(upper3x3);
        if (std::isfinite(det) && std::abs(det) > 1e-12f) {
            m_NormalMatrix = glm::transpose(glm::inverse(upper3x3));
        } else {
            m_NormalMatrix = glm::mat3(1.0f);
        }

        m_WorldDirty = false;
        return true;
    }

    const glm::mat4& GetLocalMatrix() const noexcept {
        UpdateLocalMatrixIfNeeded();
        return m_LocalMatrix;
    }

    const glm::mat4& GetWorldMatrix() const noexcept {
        if (m_ParentIndex < 0 && IsDirty()) {
            UpdateMatrices();
        }
        return m_WorldMatrix;
    }

    const glm::mat3& GetNormalMatrix() const noexcept {
        if (m_ParentIndex < 0 && IsDirty()) {
            UpdateMatrices();
        }
        return m_NormalMatrix;
    }

private:
    bool UpdateLocalMatrixIfNeeded() const noexcept {
        if (!m_LocalDirty) {
            return false;
        }

        const float lenSq = glm::dot(m_Rotation, m_Rotation);
        const glm::quat safeQuat = (lenSq > 1e-12f)
            ? glm::normalize(m_Rotation)
            : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);

        m_LocalMatrix = glm::translate(glm::mat4(1.0f), m_Position)
                      * glm::mat4_cast(safeQuat)
                      * glm::scale(glm::mat4(1.0f), m_Scale);
        m_LocalDirty = false;
        m_WorldDirty = true;
        return true;
    }

    glm::vec3 m_Position{ 0.0f, 0.0f, 0.0f };
    glm::quat m_Rotation{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::vec3 m_Scale{ 1.0f, 1.0f, 1.0f };
    int32_t m_ParentIndex = kNoParent;

    mutable bool m_LocalDirty = true;
    mutable bool m_WorldDirty = true;
    mutable bool m_ChildrenDirty = true;
    mutable glm::mat4 m_LocalMatrix{ 1.0f };
    mutable glm::mat4 m_WorldMatrix{ 1.0f };
    mutable glm::mat3 m_NormalMatrix{ 1.0f };
};

} // namespace RealityTransformer
