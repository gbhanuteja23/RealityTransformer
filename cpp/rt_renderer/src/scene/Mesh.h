#pragma once

#include "rhi/Buffer.h"
#include "rhi/VertexArray.h"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace RealityTransformer {

struct Vertex {
    glm::vec3 position{ 0.0f, 0.0f, 0.0f };
    glm::vec3 normal{ 0.0f, 1.0f, 0.0f };
    glm::vec2 texUV{ 0.0f, 0.0f };
};

static_assert(sizeof(Vertex) == 32, "Vertex must be tightly packed 32 bytes");
static_assert(std::is_trivially_copyable_v<Vertex>, "Vertex must be trivially copyable");

struct AABB {
    glm::vec3 min{ std::numeric_limits<float>::max() };
    glm::vec3 max{ std::numeric_limits<float>::lowest() };

    bool IsValid() const noexcept {
        return min.x <= max.x && min.y <= max.y && min.z <= max.z;
    }

    void Reset() noexcept {
        min = glm::vec3(std::numeric_limits<float>::max());
        max = glm::vec3(std::numeric_limits<float>::lowest());
    }

    void Expand(const glm::vec3& p) noexcept {
        min.x = (p.x < min.x) ? p.x : min.x;
        min.y = (p.y < min.y) ? p.y : min.y;
        min.z = (p.z < min.z) ? p.z : min.z;
        max.x = (p.x > max.x) ? p.x : max.x;
        max.y = (p.y > max.y) ? p.y : max.y;
        max.z = (p.z > max.z) ? p.z : max.z;
    }

    void Expand(const AABB& other) noexcept {
        if (!other.IsValid()) {
            return;
        }
        Expand(other.min);
        Expand(other.max);
    }

    glm::vec3 Center() const noexcept {
        if (!IsValid()) {
            return glm::vec3(0.0f);
        }
        return 0.5f * (min + max);
    }

    glm::vec3 Extent() const noexcept {
        if (!IsValid()) {
            return glm::vec3(0.0f);
        }
        return max - min;
    }
};

enum class MeshSourceType : uint32_t {
    Inline = 0,
    ModelFile = 1,
    ProceduralSphere = 2,
    ProceduralQuad = 3,
    ProceduralBox = 4
};

struct MeshSourceDesc {
    MeshSourceType type = MeshSourceType::Inline;
    std::string sourcePath;
    uint32_t submeshIndex = 0;
    glm::vec3 paramA{ 1.0f, 1.0f, 1.0f };
    glm::vec3 paramB{ 0.0f, 0.0f, 0.0f };
};

class Mesh {
public:
    Mesh() = default;
    ~Mesh() = default;

    Mesh(const Mesh& other);
    Mesh& operator=(const Mesh& other);
    Mesh(Mesh&& other) noexcept = default;
    Mesh& operator=(Mesh&& other) noexcept = default;

    static Mesh CreateUVSphere(
        float radius,
        uint32_t stacks = 32,
        uint32_t slices = 48,
        std::string meshName = "UVSphere");

    void ComputeBounds() noexcept;

    bool UploadToGPU();
    bool EnsureGPUUploaded();
    void ReleaseGPU() noexcept;

    void MarkGPUDirty() noexcept { m_GPUDirty = true; }
    bool IsGPUDirty() const noexcept { return m_GPUDirty; }
    bool IsUploaded() const noexcept { return m_VAO.has_value() && m_VAO->IsValid() && !m_GPUDirty; }

    const VertexArray* GetVAO() const noexcept { return m_VAO ? &(*m_VAO) : nullptr; }
    uint32_t GetIndexCount() const noexcept { return static_cast<uint32_t>(indices.size()); }
    uint32_t GetTriangleCount() const noexcept { return static_cast<uint32_t>(indices.size() / 3); }

    std::string name = "Mesh";
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    AABB localBounds{};
    int32_t defaultMaterialIndex = -1;
    MeshSourceDesc sourceDesc{};

private:
    std::optional<VertexArray> m_VAO;
    std::optional<VertexBuffer> m_VBO;
    std::optional<IndexBuffer> m_EBO;
    bool m_GPUDirty = true;
};

} // namespace RealityTransformer
