#pragma once

#include "rt_sim/physics_backend.hpp"

#include <memory>
#include <vector>

namespace rt {

// Concrete Jolt Physics backend. Uses single-threaded JobSystem per world instance
// so outer VecEnvRunner scales linearly across Ryzen CPU cores with exact determinism.
class JoltPhysicsBackend final : public IPhysicsBackend {
public:
    JoltPhysicsBackend();
    ~JoltPhysicsBackend() override;

    JoltPhysicsBackend(const JoltPhysicsBackend&) = delete;
    JoltPhysicsBackend& operator=(const JoltPhysicsBackend&) = delete;

    void reset_world(const PhysicsRegimeConfig& config) override;
    void set_gravity(float gravity_y) override;
    BodyHandle create_body(const BodyDesc& desc) override;
    void add_hinge_joint(const HingeJointDesc& desc) override;
    void add_slider_joint(const SliderJointDesc& desc) override;

    void set_body_state(BodyHandle handle, Vec3 pos, Quat rot, Vec3 lin_vel, Vec3 ang_vel) override;
    void apply_force(BodyHandle handle, Vec3 force) override;
    void apply_torque(BodyHandle handle, Vec3 torque) override;

    void step(float dt_sec, int substeps) override;

    [[nodiscard]] BodyPose get_body_pose(BodyHandle handle) const override;
    void collect_snapshot(uint64_t step_index, double sim_time_sec, SceneSnapshot& out) const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rt
