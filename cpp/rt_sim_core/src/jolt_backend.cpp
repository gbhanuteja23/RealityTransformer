#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyLockInterface.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/SliderConstraint.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#include "rt_sim/jolt_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <stdexcept>

namespace rt {

namespace {

namespace Layers {
static constexpr JPH::ObjectLayer NON_MOVING = 0;
static constexpr JPH::ObjectLayer MOVING = 1;
static constexpr JPH::ObjectLayer NO_COLLIDE = 2;
static constexpr JPH::ObjectLayer NUM_LAYERS = 3;
} // namespace Layers

namespace BroadPhaseLayers {
static constexpr JPH::BroadPhaseLayer NON_MOVING(0);
static constexpr JPH::BroadPhaseLayer MOVING(1);
static constexpr JPH::BroadPhaseLayer NO_COLLIDE(2);
static constexpr JPH::uint NUM_LAYERS = 3;
} // namespace BroadPhaseLayers

class ObjectLayerPairFilterImpl final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inObject1, JPH::ObjectLayer inObject2) const override {
        if (inObject1 == Layers::NO_COLLIDE || inObject2 == Layers::NO_COLLIDE) {
            return false;
        }
        switch (inObject1) {
            case Layers::NON_MOVING:
                return inObject2 == Layers::MOVING;
            case Layers::MOVING:
                return inObject2 == Layers::NON_MOVING || inObject2 == Layers::MOVING;
            default:
                return false;
        }
    }
};

class BPLayerInterfaceImpl final : public JPH::BroadPhaseLayerInterface {
public:
    BPLayerInterfaceImpl() {
        object_to_broad_phase_[Layers::NON_MOVING] = BroadPhaseLayers::NON_MOVING;
        object_to_broad_phase_[Layers::MOVING] = BroadPhaseLayers::MOVING;
        object_to_broad_phase_[Layers::NO_COLLIDE] = BroadPhaseLayers::NO_COLLIDE;
    }

    JPH::uint GetNumBroadPhaseLayers() const override {
        return BroadPhaseLayers::NUM_LAYERS;
    }

    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer inLayer) const override {
        return object_to_broad_phase_[inLayer];
    }

#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer inLayer) const override {
        switch (static_cast<JPH::BroadPhaseLayer::Type>(inLayer)) {
            case static_cast<JPH::BroadPhaseLayer::Type>(BroadPhaseLayers::NON_MOVING): return "NON_MOVING";
            case static_cast<JPH::BroadPhaseLayer::Type>(BroadPhaseLayers::MOVING): return "MOVING";
            case static_cast<JPH::BroadPhaseLayer::Type>(BroadPhaseLayers::NO_COLLIDE): return "NO_COLLIDE";
            default: return "UNKNOWN";
        }
    }
#endif

private:
    JPH::BroadPhaseLayer object_to_broad_phase_[Layers::NUM_LAYERS];
};

class ObjectVsBroadPhaseLayerFilterImpl final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inLayer1, JPH::BroadPhaseLayer inLayer2) const override {
        if (inLayer1 == Layers::NO_COLLIDE || inLayer2 == BroadPhaseLayers::NO_COLLIDE) {
            return false;
        }
        switch (inLayer1) {
            case Layers::NON_MOVING:
                return inLayer2 == BroadPhaseLayers::MOVING;
            case Layers::MOVING:
                return inLayer2 == BroadPhaseLayers::NON_MOVING || inLayer2 == BroadPhaseLayers::MOVING;
            default:
                return false;
        }
    }
};

void jolt_trace_impl(const char* fmt, ...) {
    (void)fmt;
}

void ensure_jolt_initialized() {
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        JPH::RegisterDefaultAllocator();
        JPH::Trace = jolt_trace_impl;
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    });
}

JPH::EAllowedDOFs to_jolt_dofs(uint8_t mask) {
    JPH::EAllowedDOFs dofs = JPH::EAllowedDOFs::None;
    if (mask & (1u << 0)) dofs |= JPH::EAllowedDOFs::TranslationX;
    if (mask & (1u << 1)) dofs |= JPH::EAllowedDOFs::TranslationY;
    if (mask & (1u << 2)) dofs |= JPH::EAllowedDOFs::TranslationZ;
    if (mask & (1u << 3)) dofs |= JPH::EAllowedDOFs::RotationX;
    if (mask & (1u << 4)) dofs |= JPH::EAllowedDOFs::RotationY;
    if (mask & (1u << 5)) dofs |= JPH::EAllowedDOFs::RotationZ;
    return dofs;
}

struct BodyRecord {
    JPH::BodyID id;
    PrimitiveType shape = PrimitiveType::Box;
    Vec3 half_extents{0.5f, 0.5f, 0.5f};
    bool is_static = false;
    std::string label;
};

} // namespace

struct JoltPhysicsBackend::Impl {
    BPLayerInterfaceImpl bp_layer_interface;
    ObjectVsBroadPhaseLayerFilterImpl obj_vs_bp_filter;
    ObjectLayerPairFilterImpl obj_vs_obj_filter;

    JPH::TempAllocatorImpl temp_allocator{2 * 1024 * 1024}; // 2 MiB per env instance
    JPH::JobSystemSingleThreaded job_system{JPH::cMaxPhysicsJobs};
    std::unique_ptr<JPH::PhysicsSystem> physics_system;

    std::vector<BodyRecord> bodies;
    std::vector<JPH::Ref<JPH::Constraint>> constraints;

    void teardown_world() {
        if (!physics_system) {
            return;
        }
        for (auto& c : constraints) {
            physics_system->RemoveConstraint(c);
        }
        constraints.clear();

        auto& bi = physics_system->GetBodyInterfaceNoLock();
        for (const auto& rec : bodies) {
            if (!rec.id.IsInvalid()) {
                bi.RemoveBody(rec.id);
                bi.DestroyBody(rec.id);
            }
        }
        bodies.clear();
        physics_system.reset();
    }
};

JoltPhysicsBackend::JoltPhysicsBackend() {
    ensure_jolt_initialized();
    impl_ = std::make_unique<Impl>();
}

JoltPhysicsBackend::~JoltPhysicsBackend() {
    if (impl_) {
        impl_->teardown_world();
    }
}

void JoltPhysicsBackend::reset_world(const PhysicsRegimeConfig& config) {
    impl_->teardown_world();

    impl_->physics_system = std::make_unique<JPH::PhysicsSystem>();
    constexpr JPH::uint cMaxBodies = 128;
    constexpr JPH::uint cNumBodyMutexes = 0; // auto
    constexpr JPH::uint cMaxBodyPairs = 256;
    constexpr JPH::uint cMaxContactConstraints = 256;

    impl_->physics_system->Init(
        cMaxBodies,
        cNumBodyMutexes,
        cMaxBodyPairs,
        cMaxContactConstraints,
        impl_->bp_layer_interface,
        impl_->obj_vs_bp_filter,
        impl_->obj_vs_obj_filter);

    impl_->physics_system->SetGravity(JPH::Vec3(0.0f, config.gravity_y, 0.0f));

    JPH::PhysicsSettings settings = impl_->physics_system->GetPhysicsSettings();
    settings.mDeterministicSimulation = true;
    settings.mNumVelocitySteps = (config.regime == PhysicsRegime::HighFidelity) ? 12 : 8;
    settings.mNumPositionSteps = (config.regime == PhysicsRegime::HighFidelity) ? 4 : 2;
    impl_->physics_system->SetPhysicsSettings(settings);
}

void JoltPhysicsBackend::set_gravity(float gravity_y) {
    if (impl_ && impl_->physics_system) {
        impl_->physics_system->SetGravity(JPH::Vec3(0.0f, gravity_y, 0.0f));
    }
}

BodyHandle JoltPhysicsBackend::create_body(const BodyDesc& desc) {
    if (!impl_->physics_system) {
        throw std::runtime_error("JoltPhysicsBackend::create_body called before reset_world");
    }

    JPH::RefConst<JPH::Shape> shape;
    switch (desc.shape) {
        case PrimitiveType::Box:
        case PrimitiveType::Plane: {
            const float hx = std::max(desc.half_extents.x, 0.01f);
            const float hy = std::max(desc.half_extents.y, 0.01f);
            const float hz = std::max(desc.half_extents.z, 0.01f);
            const float convex_radius = std::min({0.02f, hx * 0.5f, hy * 0.5f, hz * 0.5f});
            shape = new JPH::BoxShape(JPH::Vec3(hx, hy, hz), convex_radius);
            break;
        }
        case PrimitiveType::Sphere: {
            shape = new JPH::SphereShape(std::max(desc.half_extents.x, 0.01f));
            break;
        }
        case PrimitiveType::Capsule: {
            shape = new JPH::CapsuleShape(
                std::max(desc.half_extents.y, 0.01f),
                std::max(desc.half_extents.x, 0.01f));
            break;
        }
        case PrimitiveType::Cylinder: {
            const float r = std::max(desc.half_extents.x, 0.01f);
            const float hh = std::max(desc.half_extents.y, 0.01f);
            shape = new JPH::CylinderShape(hh, r, std::min({0.02f, r * 0.5f, hh * 0.5f}));
            break;
        }
    }

    const float com_len_sq =
        desc.com_offset.x * desc.com_offset.x +
        desc.com_offset.y * desc.com_offset.y +
        desc.com_offset.z * desc.com_offset.z;
    if (!desc.is_static && com_len_sq > 1e-10f) {
        JPH::OffsetCenterOfMassShapeSettings com_settings(
            JPH::Vec3(desc.com_offset.x, desc.com_offset.y, desc.com_offset.z), shape);
        auto res = com_settings.Create();
        if (res.IsValid()) {
            shape = res.Get();
        }
    }

    const Quat q = desc.rotation.canonicalized();
    JPH::ObjectLayer layer = desc.is_static ? Layers::NON_MOVING : Layers::MOVING;
    if (!desc.enable_collisions) {
        layer = Layers::NO_COLLIDE;
    }

    JPH::BodyCreationSettings bcs(
        shape,
        JPH::RVec3(desc.position.x, desc.position.y, desc.position.z),
        JPH::Quat(q.x, q.y, q.z, q.w),
        desc.is_static ? JPH::EMotionType::Static : JPH::EMotionType::Dynamic,
        layer);

    bcs.mFriction = desc.friction;
    bcs.mRestitution = desc.restitution;
    bcs.mLinearDamping = desc.linear_damping;
    bcs.mAngularDamping = desc.angular_damping;
    bcs.mAllowSleeping = desc.allow_sleep;

    if (!desc.is_static) {
        bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
        bcs.mMassPropertiesOverride.mMass = std::max(desc.mass, 0.01f);
        bcs.mAllowedDOFs = to_jolt_dofs(desc.allowed_dofs_mask);
    }

    auto& bi = impl_->physics_system->GetBodyInterfaceNoLock();
    const JPH::BodyID id = bi.CreateAndAddBody(
        bcs, desc.is_static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);

    const auto handle = static_cast<BodyHandle>(impl_->bodies.size());
    impl_->bodies.push_back(BodyRecord{id, desc.shape, desc.half_extents, desc.is_static, desc.label});
    return handle;
}

void JoltPhysicsBackend::add_hinge_joint(const HingeJointDesc& desc) {
    auto& lock = impl_->physics_system->GetBodyLockInterfaceNoLock();
    JPH::Body* b1 = lock.TryGetBody(impl_->bodies.at(desc.body1).id);
    JPH::Body* b2 = lock.TryGetBody(impl_->bodies.at(desc.body2).id);
    if (!b1 || !b2) {
        throw std::runtime_error("JoltPhysicsBackend::add_hinge_joint invalid body handle");
    }

    JPH::HingeConstraintSettings settings;
    settings.mSpace = JPH::EConstraintSpace::WorldSpace;
    settings.mPoint1 = JPH::RVec3(desc.world_point.x, desc.world_point.y, desc.world_point.z);
    settings.mPoint2 = settings.mPoint1;
    settings.mHingeAxis1 = JPH::Vec3(desc.hinge_axis.x, desc.hinge_axis.y, desc.hinge_axis.z).Normalized();
    settings.mHingeAxis2 = settings.mHingeAxis1;
    settings.mNormalAxis1 = JPH::Vec3(desc.normal_axis.x, desc.normal_axis.y, desc.normal_axis.z).Normalized();
    settings.mNormalAxis2 = settings.mNormalAxis1;

    JPH::Ref<JPH::Constraint> constraint = settings.Create(*b1, *b2);
    impl_->physics_system->AddConstraint(constraint);
    impl_->constraints.push_back(constraint);
}

void JoltPhysicsBackend::add_slider_joint(const SliderJointDesc& desc) {
    auto& lock = impl_->physics_system->GetBodyLockInterfaceNoLock();
    JPH::Body* b1 = lock.TryGetBody(impl_->bodies.at(desc.body1).id);
    JPH::Body* b2 = lock.TryGetBody(impl_->bodies.at(desc.body2).id);
    if (!b1 || !b2) {
        throw std::runtime_error("JoltPhysicsBackend::add_slider_joint invalid body handle");
    }

    JPH::SliderConstraintSettings settings;
    settings.mSpace = JPH::EConstraintSpace::WorldSpace;
    settings.mAutoDetectPoint = true;
    settings.SetSliderAxis(JPH::Vec3(desc.slider_axis.x, desc.slider_axis.y, desc.slider_axis.z).Normalized());
    settings.mLimitsMin = desc.limits_min;
    settings.mLimitsMax = desc.limits_max;

    JPH::Ref<JPH::Constraint> constraint = settings.Create(*b1, *b2);
    impl_->physics_system->AddConstraint(constraint);
    impl_->constraints.push_back(constraint);
}

void JoltPhysicsBackend::set_body_state(BodyHandle handle, Vec3 pos, Quat rot, Vec3 lin_vel, Vec3 ang_vel) {
    auto& bi = impl_->physics_system->GetBodyInterfaceNoLock();
    const JPH::BodyID id = impl_->bodies.at(handle).id;
    const Quat q = rot.canonicalized();
    bi.SetPositionAndRotation(
        id,
        JPH::RVec3(pos.x, pos.y, pos.z),
        JPH::Quat(q.x, q.y, q.z, q.w),
        JPH::EActivation::Activate);
    bi.SetLinearAndAngularVelocity(
        id,
        JPH::Vec3(lin_vel.x, lin_vel.y, lin_vel.z),
        JPH::Vec3(ang_vel.x, ang_vel.y, ang_vel.z));
}

void JoltPhysicsBackend::apply_force(BodyHandle handle, Vec3 force) {
    auto& bi = impl_->physics_system->GetBodyInterfaceNoLock();
    bi.AddForce(impl_->bodies.at(handle).id, JPH::Vec3(force.x, force.y, force.z));
}

void JoltPhysicsBackend::apply_torque(BodyHandle handle, Vec3 torque) {
    auto& bi = impl_->physics_system->GetBodyInterfaceNoLock();
    bi.AddTorque(impl_->bodies.at(handle).id, JPH::Vec3(torque.x, torque.y, torque.z));
}

void JoltPhysicsBackend::step(float dt_sec, int substeps) {
    const int clamped_steps = std::max(1, substeps);
    impl_->physics_system->Update(dt_sec, clamped_steps, &impl_->temp_allocator, &impl_->job_system);
}

BodyPose JoltPhysicsBackend::get_body_pose(BodyHandle handle) const {
    const auto& rec = impl_->bodies.at(handle);
    const auto& bi = impl_->physics_system->GetBodyInterfaceNoLock();

    const JPH::RVec3 p = bi.GetPosition(rec.id);
    const JPH::Quat r = bi.GetRotation(rec.id);
    const JPH::Vec3 lv = bi.GetLinearVelocity(rec.id);
    const JPH::Vec3 av = bi.GetAngularVelocity(rec.id);
    const Quat q = Quat{r.GetX(), r.GetY(), r.GetZ(), r.GetW()}.canonicalized();

    BodyPose pose{};
    pose.body_id = handle;
    pose.shape = rec.shape;
    pose.half_extents = {rec.half_extents.x, rec.half_extents.y, rec.half_extents.z};
    pose.pos = {static_cast<float>(p.GetX()), static_cast<float>(p.GetY()), static_cast<float>(p.GetZ())};
    pose.quat = {q.x, q.y, q.z, q.w};
    pose.lin_vel = {lv.GetX(), lv.GetY(), lv.GetZ()};
    pose.ang_vel = {av.GetX(), av.GetY(), av.GetZ()};
    pose.is_static = rec.is_static ? 1u : 0u;
    pose.label = rec.label;
    return pose;
}

void JoltPhysicsBackend::collect_snapshot(uint64_t step_index, double sim_time_sec, SceneSnapshot& out) const {
    out.step_index = step_index;
    out.sim_time_sec = sim_time_sec;
    out.ground_truth.clear();
    out.ground_truth.reserve(impl_->bodies.size());
    for (BodyHandle h = 0; h < static_cast<BodyHandle>(impl_->bodies.size()); ++h) {
        out.ground_truth.push_back(get_body_pose(h));
    }
}

} // namespace rt
