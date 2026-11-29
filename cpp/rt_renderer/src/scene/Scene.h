#pragma once

#include "rhi/Texture2D.h"
#include "scene/Camera.h"
#include "scene/Entity.h"
#include "scene/Material.h"
#include "scene/Mesh.h"

#include <glm/vec3.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace RealityTransformer {

enum class EnvironmentType : uint32_t {
    ProceduralSky = 0,
    SolidColor = 1,
    SkyGradient = ProceduralSky
};

struct EnvironmentSettings {
    EnvironmentType type = EnvironmentType::ProceduralSky;
    glm::vec3 skyZenithColor{ 0.14f, 0.30f, 0.62f };
    glm::vec3 skyHorizonColor{ 0.68f, 0.80f, 0.94f };
    glm::vec3 groundColor{ 0.12f, 0.11f, 0.10f };
    float intensity = 1.0f;
};

class Scene {
public:
    Scene() = default;

    uint32_t AddMaterial(Material material);
    uint32_t AddMesh(Mesh mesh);
    uint32_t CreateEntity(std::string name, int32_t meshIdx = Entity::kInvalidIndex, int32_t materialIdx = Entity::kInvalidIndex);

    bool SetEntityParent(uint32_t childIdx, int32_t newParentIdx);
    bool UpdateTransforms();
    void Clear();

    bool IsGeometryDirty() const noexcept { return m_GeometryDirty; }
    void MarkGeometryDirty() noexcept { m_GeometryDirty = true; }
    void ClearGeometryDirty() noexcept { m_GeometryDirty = false; }

    bool IsMaterialsDirty() const noexcept { return m_MaterialsDirty; }
    void MarkMaterialsDirty() noexcept { m_MaterialsDirty = true; }
    void ClearMaterialsDirty() noexcept { m_MaterialsDirty = false; }

    bool IsEnvironmentDirty() const noexcept { return m_EnvironmentDirty; }
    void MarkEnvironmentDirty() noexcept { m_EnvironmentDirty = true; }
    void ClearEnvironmentDirty() noexcept { m_EnvironmentDirty = false; }

    Camera camera;
    std::vector<Entity> entities;
    std::vector<Mesh> meshes;
    std::vector<Material> materials;
    EnvironmentSettings environment{};
    std::vector<Texture2D> textures;

private:
    bool UpdateEntityHierarchy(uint32_t entityIdx, const glm::mat4& parentWorld, bool parentDirty, std::vector<uint8_t>& visited);

    uint32_t m_NextEntityId = 1;
    bool m_GeometryDirty = true;
    bool m_MaterialsDirty = true;
    bool m_EnvironmentDirty = true;
};

} // namespace RealityTransformer
