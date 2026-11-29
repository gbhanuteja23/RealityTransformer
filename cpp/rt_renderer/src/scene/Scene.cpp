#include "scene/Scene.h"

#include "core/Logger.h"

#include <algorithm>

namespace RealityTransformer {

uint32_t Scene::AddMaterial(Material material) {
    const uint32_t idx = static_cast<uint32_t>(materials.size());
    materials.push_back(std::move(material));
    m_MaterialsDirty = true;
    return idx;
}

uint32_t Scene::AddMesh(Mesh mesh) {
    const uint32_t idx = static_cast<uint32_t>(meshes.size());
    meshes.push_back(std::move(mesh));
    m_GeometryDirty = true;
    return idx;
}

uint32_t Scene::CreateEntity(std::string name, int32_t meshIdx, int32_t materialIdx) {
    const uint32_t idx = static_cast<uint32_t>(entities.size());
    Entity entity;
    entity.id = m_NextEntityId++;
    entity.name = std::move(name);
    entity.meshIndex = meshIdx;
    entity.materialIndex = materialIdx;
    entity.parentIndex = Entity::kInvalidIndex;
    entity.transform.SetParentIndex(Transform::kNoParent);
    entities.push_back(std::move(entity));
    m_GeometryDirty = true;
    return idx;
}

bool Scene::SetEntityParent(uint32_t childIdx, int32_t newParentIdx) {
    if (childIdx >= entities.size()) {
        Logger::Error("Scene", "SetEntityParent: child index out of range");
        return false;
    }

    if (newParentIdx != Entity::kInvalidIndex) {
        if (newParentIdx < 0 || static_cast<uint32_t>(newParentIdx) >= entities.size()) {
            Logger::Error("Scene", "SetEntityParent: parent index out of range");
            return false;
        }
        if (static_cast<uint32_t>(newParentIdx) == childIdx) {
            Logger::Error("Scene", "SetEntityParent: entity cannot parent itself");
            return false;
        }

        // Cycle check: walk ancestors of newParentIdx
        int32_t cursor = newParentIdx;
        size_t steps = 0;
        while (cursor != Entity::kInvalidIndex && steps <= entities.size()) {
            if (static_cast<uint32_t>(cursor) == childIdx) {
                Logger::Error("Scene", "SetEntityParent: cyclic parent hierarchy rejected");
                return false;
            }
            const uint32_t uCursor = static_cast<uint32_t>(cursor);
            if (uCursor >= entities.size()) {
                break;
            }
            cursor = entities[uCursor].parentIndex;
            ++steps;
        }
        if (steps > entities.size()) {
            Logger::Error("Scene", "SetEntityParent: pre-existing cycle detected in hierarchy");
            return false;
        }
    }

    Entity& child = entities[childIdx];
    const int32_t oldParentIdx = child.parentIndex;
    if (oldParentIdx == newParentIdx) {
        return true;
    }

    // Detach from old parent
    if (oldParentIdx != Entity::kInvalidIndex && static_cast<uint32_t>(oldParentIdx) < entities.size()) {
        auto& siblings = entities[static_cast<uint32_t>(oldParentIdx)].children;
        siblings.erase(std::remove(siblings.begin(), siblings.end(), childIdx), siblings.end());
    }

    // Attach to new parent
    child.parentIndex = newParentIdx;
    child.transform.SetParentIndex(newParentIdx);
    if (newParentIdx != Entity::kInvalidIndex) {
        auto& newSiblings = entities[static_cast<uint32_t>(newParentIdx)].children;
        if (std::find(newSiblings.begin(), newSiblings.end(), childIdx) == newSiblings.end()) {
            newSiblings.push_back(childIdx);
        }
    }

    child.transform.MarkDirty();
    m_GeometryDirty = true;
    return true;
}

bool Scene::UpdateEntityHierarchy(
    uint32_t entityIdx,
    const glm::mat4& parentWorld,
    bool parentDirty,
    std::vector<uint8_t>& visited)
{
    if (entityIdx >= entities.size() || visited[entityIdx] != 0u) {
        return false;
    }
    visited[entityIdx] = 1u;

    Entity& entity = entities[entityIdx];
    const bool updated = entity.transform.UpdateMatrices(parentWorld, parentDirty);
    const bool childrenDirty = entity.transform.ConsumeChildrenDirty();
    bool anyUpdated = updated || childrenDirty;

    const glm::mat4& worldMat = entity.transform.GetWorldMatrix();
    const bool propagateDirty = parentDirty || updated || childrenDirty;

    // Copy children list index-wise in case of unexpected mutation, though none occurs here
    for (const uint32_t childIdx : entity.children) {
        if (UpdateEntityHierarchy(childIdx, worldMat, propagateDirty, visited)) {
            anyUpdated = true;
        }
    }

    return anyUpdated;
}

bool Scene::UpdateTransforms() {
    std::vector<uint8_t> visited(entities.size(), 0u);
    bool anyUpdated = false;

    for (uint32_t i = 0; i < static_cast<uint32_t>(entities.size()); ++i) {
        if (entities[i].parentIndex == Entity::kInvalidIndex) {
            if (UpdateEntityHierarchy(i, glm::mat4(1.0f), false, visited)) {
                anyUpdated = true;
            }
        }
    }

    // Fallback pass for any orphaned entities with invalid parentIndex
    for (uint32_t i = 0; i < static_cast<uint32_t>(entities.size()); ++i) {
        if (visited[i] == 0u) {
            if (UpdateEntityHierarchy(i, glm::mat4(1.0f), false, visited)) {
                anyUpdated = true;
            }
        }
    }

    if (anyUpdated) {
        m_GeometryDirty = true;
    }
    return anyUpdated;
}

void Scene::Clear() {
    entities.clear();
    meshes.clear();
    materials.clear();
    textures.clear();
    environment = EnvironmentSettings{};
    camera = Camera{};
    m_NextEntityId = 1;
    m_GeometryDirty = true;
    m_MaterialsDirty = true;
    m_EnvironmentDirty = true;
}

} // namespace RealityTransformer
