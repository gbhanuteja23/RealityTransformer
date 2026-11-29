#include "scene/Mesh.h"

#include "core/Logger.h"

#include <glad/gl.h>
#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace RealityTransformer {

Mesh::Mesh(const Mesh& other)
    : name(other.name)
    , vertices(other.vertices)
    , indices(other.indices)
    , localBounds(other.localBounds)
    , defaultMaterialIndex(other.defaultMaterialIndex)
    , sourceDesc(other.sourceDesc)
    , m_GPUDirty(true)
{
}

Mesh& Mesh::operator=(const Mesh& other) {
    if (this == &other) {
        return *this;
    }
    name = other.name;
    vertices = other.vertices;
    indices = other.indices;
    localBounds = other.localBounds;
    defaultMaterialIndex = other.defaultMaterialIndex;
    sourceDesc = other.sourceDesc;
    ReleaseGPU();
    return *this;
}

Mesh Mesh::CreateUVSphere(float radius, uint32_t stacks, uint32_t slices, std::string meshName) {
    Mesh mesh;
    mesh.name = std::move(meshName);
    const float safeRadius = std::max(radius, 1e-4f);
    const uint32_t safeStacks = std::max<uint32_t>(stacks, 4u);
    const uint32_t safeSlices = std::max<uint32_t>(slices, 6u);

    mesh.sourceDesc.type = MeshSourceType::ProceduralSphere;
    mesh.sourceDesc.paramA = glm::vec3(safeRadius, static_cast<float>(safeStacks), static_cast<float>(safeSlices));

    const uint32_t ringVertexCount = safeSlices + 1u;
    mesh.vertices.reserve(2u + (safeStacks - 1u) * ringVertexCount);

    // Single north pole vertex (eliminates zero-area pole triangles)
    mesh.vertices.push_back(Vertex{
        glm::vec3(0.0f, safeRadius, 0.0f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        glm::vec2(0.5f, 1.0f)
    });

    const float pi = glm::pi<float>();
    const float twoPi = glm::two_pi<float>();

    for (uint32_t i = 1; i < safeStacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(safeStacks);
        const float theta = pi * v;
        const float sinTheta = std::sin(theta);
        const float cosTheta = std::cos(theta);

        for (uint32_t j = 0; j <= safeSlices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(safeSlices);
            const float phi = twoPi * u;
            const glm::vec3 dir(
                sinTheta * std::cos(phi),
                cosTheta,
                sinTheta * std::sin(phi));

            mesh.vertices.push_back(Vertex{
                safeRadius * dir,
                glm::normalize(dir),
                glm::vec2(1.0f - u, 1.0f - v)
            });
        }
    }

    // Single south pole vertex
    const uint32_t southPoleIdx = static_cast<uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back(Vertex{
        glm::vec3(0.0f, -safeRadius, 0.0f),
        glm::vec3(0.0f, -1.0f, 0.0f),
        glm::vec2(0.5f, 0.0f)
    });

    auto ringStart = [ringVertexCount](uint32_t ringIndex) -> uint32_t {
        return 1u + (ringIndex - 1u) * ringVertexCount;
    };

    mesh.indices.reserve((safeSlices * 2u + (safeStacks - 2u) * safeSlices * 2u) * 3u);

    // North cap (CCW outward)
    const uint32_t firstRing = ringStart(1u);
    for (uint32_t j = 0; j < safeSlices; ++j) {
        mesh.indices.push_back(0u);
        mesh.indices.push_back(firstRing + j + 1u);
        mesh.indices.push_back(firstRing + j);
    }

    // Middle latitude bands (CCW outward)
    for (uint32_t i = 1; i + 1 < safeStacks; ++i) {
        const uint32_t r0 = ringStart(i);
        const uint32_t r1 = ringStart(i + 1u);
        for (uint32_t j = 0; j < safeSlices; ++j) {
            mesh.indices.push_back(r0 + j);
            mesh.indices.push_back(r0 + j + 1u);
            mesh.indices.push_back(r1 + j + 1u);

            mesh.indices.push_back(r0 + j);
            mesh.indices.push_back(r1 + j + 1u);
            mesh.indices.push_back(r1 + j);
        }
    }

    // South cap (CCW outward)
    const uint32_t lastRing = ringStart(safeStacks - 1u);
    for (uint32_t j = 0; j < safeSlices; ++j) {
        mesh.indices.push_back(southPoleIdx);
        mesh.indices.push_back(lastRing + j);
        mesh.indices.push_back(lastRing + j + 1u);
    }

    mesh.ComputeBounds();
    return mesh;
}

void Mesh::ComputeBounds() noexcept {
    localBounds.Reset();
    for (const Vertex& v : vertices) {
        localBounds.Expand(v.position);
    }
}

bool Mesh::UploadToGPU() {
    if (vertices.empty() || indices.empty()) {
        ReleaseGPU();
        Logger::Warn("Mesh", "Cannot upload empty mesh '" + name + "' to GPU");
        return false;
    }

    if (glCreateVertexArrays == nullptr || glCreateBuffers == nullptr) {
        Logger::Error("Mesh", "OpenGL 4.6 context not active while uploading mesh '" + name + "'");
        return false;
    }

    auto vbo = VertexBuffer::Create<Vertex>(std::span<const Vertex>(vertices), BufferUsage::Static);
    auto ebo = IndexBuffer::Create(std::span<const uint32_t>(indices), BufferUsage::Static);
    auto vao = VertexArray::Create();
    if (!vbo || !ebo || !vao) {
        Logger::Error("Mesh", "Failed to allocate GPU VAO/VBO/EBO for mesh '" + name + "'");
        return false;
    }

    const std::array<VertexAttribute, 3> attrs = {
        VertexAttribute{ 0u, 3u, GL_FLOAT, false, static_cast<uint32_t>(offsetof(Vertex, position)) },
        VertexAttribute{ 1u, 3u, GL_FLOAT, false, static_cast<uint32_t>(offsetof(Vertex, normal)) },
        VertexAttribute{ 2u, 2u, GL_FLOAT, false, static_cast<uint32_t>(offsetof(Vertex, texUV)) }
    };

    vao->AttachVertexBuffer(0u, *vbo, static_cast<GLsizei>(sizeof(Vertex)), attrs);
    vao->AttachIndexBuffer(*ebo);

    m_VBO = std::move(vbo);
    m_EBO = std::move(ebo);
    m_VAO = std::move(vao);
    m_GPUDirty = false;
    return true;
}

bool Mesh::EnsureGPUUploaded() {
    if (IsUploaded()) {
        return true;
    }
    return UploadToGPU();
}

void Mesh::ReleaseGPU() noexcept {
    m_VAO.reset();
    m_VBO.reset();
    m_EBO.reset();
    m_GPUDirty = true;
}

} // namespace RealityTransformer
