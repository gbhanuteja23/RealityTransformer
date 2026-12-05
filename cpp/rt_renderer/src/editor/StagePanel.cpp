#include "editor/StagePanel.h"

#include <imgui.h>

#include <algorithm>
#include <string>

namespace RealityTransformer {

namespace {

ImVec4 PrimTypeColor(rt::usd::UsdPrimType type) {
    switch (type) {
        case rt::usd::UsdPrimType::Xform:        return ImVec4(0.62f, 0.72f, 0.86f, 1.0f);
        case rt::usd::UsdPrimType::Cube:
        case rt::usd::UsdPrimType::Sphere:
        case rt::usd::UsdPrimType::Cylinder:
        case rt::usd::UsdPrimType::Capsule:      return ImVec4(0.22f, 0.78f, 0.98f, 1.0f);
        case rt::usd::UsdPrimType::Mesh:         return ImVec4(0.55f, 0.88f, 0.56f, 1.0f);
        case rt::usd::UsdPrimType::Material:
        case rt::usd::UsdPrimType::Shader:       return ImVec4(0.95f, 0.55f, 0.78f, 1.0f);
        case rt::usd::UsdPrimType::PhysicsScene: return ImVec4(0.96f, 0.72f, 0.24f, 1.0f);
        default:                                 return ImVec4(0.75f, 0.75f, 0.78f, 1.0f);
    }
}

} // namespace

void StagePanel::RenderPrimNodeRecursive(
    StageManager& stageManager,
    Scene& scene,
    uint32_t primIdx)
{
    const auto& stage = stageManager.GetStage();
    if (primIdx >= stage.prims.size()) {
        return;
    }
    const auto& prim = stage.prims[primIdx];
    if (prim.type == rt::usd::UsdPrimType::Shader) {
        return;
    }

    ImGui::PushID(static_cast<int>(primIdx));

    // Compact visibility toggle for renderable/xformable prims
    const bool toggleable =
        prim.type != rt::usd::UsdPrimType::Material &&
        prim.type != rt::usd::UsdPrimType::Scope &&
        prim.type != rt::usd::UsdPrimType::PhysicsScene;
    if (toggleable) {
        bool vis = prim.visible;
        if (ImGui::Checkbox("##vis", &vis)) {
            stageManager.SetPrimVisible(scene, primIdx, vis);
        }
        ImGui::SameLine();
    }

    bool hasVisibleChildren = false;
    for (uint32_t c : prim.children) {
        if (c < stage.prims.size() && stage.prims[c].type != rt::usd::UsdPrimType::Shader) {
            hasVisibleChildren = true;
            break;
        }
    }

    ImGuiTreeNodeFlags flags =
        ImGuiTreeNodeFlags_OpenOnArrow |
        ImGuiTreeNodeFlags_SpanAvailWidth |
        ImGuiTreeNodeFlags_DefaultOpen;
    if (!hasVisibleChildren) {
        flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
    }
    if (m_SelectedPrimIndex == static_cast<int32_t>(primIdx)) {
        flags |= ImGuiTreeNodeFlags_Selected;
    }

    const bool open = ImGui::TreeNodeEx(prim.name.c_str(), flags);
    if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) {
        m_SelectedPrimIndex = static_cast<int32_t>(primIdx);
    }

    // Inline type + UsdPhysics tags
    ImGui::SameLine();
    ImGui::TextColored(PrimTypeColor(prim.type), "[%s]", rt::usd::UsdPrimTypeToString(prim.type));
    if (prim.physics.has_rigid_body) {
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.98f, 0.72f, 0.24f, 1.0f), prim.physics.kinematic ? "[Kin]" : "[RB]");
    } else if (prim.physics.has_collider) {
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.58f, 0.74f, 0.56f, 1.0f), "[Col]");
    }

    if (hasVisibleChildren && open) {
        for (uint32_t childIdx : prim.children) {
            RenderPrimNodeRecursive(stageManager, scene, childIdx);
        }
        ImGui::TreePop();
    }

    ImGui::PopID();
}

void StagePanel::OnImGuiRender(
    StageManager& stageManager,
    Scene& scene,
    PoseDriveOwner driveOwner,
    const std::function<void(int32_t)>& onJumpToMaterial)
{
    if (!ImGui::Begin("Stage")) {
        ImGui::End();
        return;
    }

    const auto& stage = stageManager.GetStage();
    const auto& bridge = stageManager.GetBridgeStatus();

    // Header summary: Stage name, upAxis, prim count, warnings
    ImGui::TextColored(ImVec4(0.22f, 0.78f, 0.98f, 1.0f), "%s", stageManager.GetStageLabel().c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("(%s-up | %zu prims)",
        stage.up_axis == rt::usd::UpAxis::Z ? "Z" : "Y",
        stage.prims.size());

    if (!stage.warnings.empty()) {
        ImGui::TextColored(ImVec4(0.98f, 0.74f, 0.24f, 1.0f),
            "! %zu USD warning(s) (hover)", stage.warnings.size());
        if (ImGui::IsItemHovered()) {
            ImGui::BeginTooltip();
            for (const auto& w : stage.warnings) {
                ImGui::TextUnformatted(w.c_str());
            }
            ImGui::EndTooltip();
        }
    }

    // External Python State Bridge status strip
    if (bridge.running) {
        if (bridge.activeStream) {
            ImGui::TextColored(ImVec4(0.24f, 0.92f, 0.62f, 1.0f),
                "Bridge LIVE: %s (step %llu, %s:%u)",
                bridge.lastSourceName.empty() ? "Python" : bridge.lastSourceName.c_str(),
                static_cast<unsigned long long>(bridge.lastStepIndex),
                bridge.bindHost.c_str(),
                static_cast<unsigned>(bridge.port));
        } else {
            ImGui::TextDisabled("Bridge listening: UDP %s:%u (waiting for Python)",
                bridge.bindHost.c_str(), static_cast<unsigned>(bridge.port));
        }
    }

    ImGui::Separator();

    // Clamp stale selection
    if (m_SelectedPrimIndex >= static_cast<int32_t>(stage.prims.size())) {
        m_SelectedPrimIndex = -1;
    }

    // Upper scrollable USD Prim Hierarchy tree
    const float availH = ImGui::GetContentRegionAvail().y;
    const float treeHeight = std::max(140.0f, availH * 0.48f);
    if (ImGui::BeginChild("UsdPrimTree", ImVec2(0.0f, treeHeight), ImGuiChildFlags_Borders)) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(stage.prims.size()); ++i) {
            if (stage.prims[i].parent_index < 0) {
                RenderPrimNodeRecursive(stageManager, scene, i);
            }
        }
    }
    ImGui::EndChild();

    ImGui::Separator();

    // Lower Inline Prim Property Inspector
    if (m_SelectedPrimIndex < 0) {
        ImGui::TextDisabled("Select a prim above to inspect Transform, UsdPhysics, and Material.");
        ImGui::End();
        return;
    }

    const uint32_t selIdx = static_cast<uint32_t>(m_SelectedPrimIndex);
    const auto& prim = stage.prims[selIdx];

    ImGui::Text("Prim: %s", prim.path.c_str());
    ImGui::TextDisabled("Type: %s", rt::usd::UsdPrimTypeToString(prim.type));

    const bool isXformable =
        prim.type != rt::usd::UsdPrimType::Material &&
        prim.type != rt::usd::UsdPrimType::Shader &&
        prim.type != rt::usd::UsdPrimType::Scope &&
        prim.type != rt::usd::UsdPrimType::PhysicsScene;

    if (isXformable) {
        // Guardrail 4: Explicitly gate Transform sliders when live Jolt or UDP State Bridge owns poses
        const bool drivenByJolt = (driveOwner == PoseDriveOwner::JoltSimulation);
        const bool drivenByBridge = (driveOwner == PoseDriveOwner::PythonStateBridge);
        const bool isDriven = drivenByJolt || drivenByBridge;

        if (drivenByJolt) {
            ImGui::TextColored(ImVec4(0.98f, 0.72f, 0.24f, 1.0f),
                "Driven by Jolt Simulation (Pause in World Model Studio to edit)");
        } else if (drivenByBridge) {
            ImGui::TextColored(ImVec4(0.24f, 0.92f, 0.62f, 1.0f),
                "Driven by Python State Bridge (%s)",
                bridge.lastSourceName.empty() ? "External" : bridge.lastSourceName.c_str());
        }

        glm::vec3 posY(0.0f), eulerDegY(0.0f), scaleY(1.0f);
        if (stageManager.GetPrimLocalTransformCanonical(scene, selIdx, posY, eulerDegY, scaleY)) {
            const float neededLabel = ImGui::CalcTextSize("Rotate (deg)").x + ImGui::GetStyle().ItemInnerSpacing.x + 8.0f;
            const float labelSpace = std::min(neededLabel, ImGui::GetContentRegionAvail().x * 0.45f);
            ImGui::PushItemWidth(-labelSpace);
            ImGui::BeginDisabled(isDriven);

            bool xformChanged = false;
            if (ImGui::DragFloat3("Translate", &posY.x, 0.02f, -500.0f, 500.0f, "%.3f")) {
                xformChanged = true;
            }
            if (ImGui::DragFloat3("Rotate (deg)", &eulerDegY.x, 0.5f, -360.0f, 360.0f, "%.1f")) {
                xformChanged = true;
            }
            if (ImGui::DragFloat3("Scale", &scaleY.x, 0.01f, 0.01f, 100.0f, "%.3f")) {
                xformChanged = true;
            }

            if (xformChanged && !isDriven) {
                stageManager.SetPrimLocalTransformCanonical(scene, selIdx, posY, eulerDegY, scaleY);
            }

            ImGui::EndDisabled();
            ImGui::PopItemWidth();
        }
    }

    // UsdPhysics & resolved PhysicsMaterialAPI section
    if (prim.physics.has_rigid_body || prim.physics.has_collider) {
        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.96f, 0.72f, 0.24f, 1.0f), "UsdPhysics");
        ImGui::Text("RigidBody: %s | Collider: %s",
            prim.physics.has_rigid_body ? (prim.physics.kinematic ? "Kinematic" : "Dynamic") : "Static",
            prim.physics.has_collider ? "Yes" : "No");
        if (prim.physics.has_rigid_body) {
            ImGui::Text("Mass: %.2f kg", prim.physics.mass);
        }
        const auto pm = stage.ResolvePhysicsMaterial(prim);
        if (pm.has_physics_material) {
            ImGui::Text("Friction (S/D): %.2f / %.2f | Rest: %.2f",
                pm.static_friction, pm.dynamic_friction, pm.restitution);
        }
        if (!prim.physics.physics_material_binding.empty()) {
            ImGui::TextDisabled("PhysMat: %s", prim.physics.physics_material_binding.c_str());
        }
    }

    // Material Binding + quick jump to Material Editor
    if (!prim.material_binding.empty()) {
        ImGui::Separator();
        ImGui::TextDisabled("Material: %s", prim.material_binding.c_str());
        const int32_t sceneMatIdx = stageManager.FindSceneMaterialIndexForPrim(selIdx);
        if (sceneMatIdx >= 0 && onJumpToMaterial) {
            if (ImGui::Button("Edit in Material Editor")) {
                onJumpToMaterial(sceneMatIdx);
            }
        }
    }

    ImGui::End();
}

} // namespace RealityTransformer
