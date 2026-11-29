#pragma once

#include "rt_sim/env.hpp"
#include "rt_sim/jolt_backend.hpp"

#include <array>
#include <random>

namespace rt {

class RoverPusher3DEnv final : public IEnvironment {
public:
    explicit RoverPusher3DEnv(const PhysicsRegimeConfig& regime = PhysicsRegimeConfig::make_nominal());

    [[nodiscard]] EnvSpec spec() const override;
    void set_physics_regime(const PhysicsRegimeConfig& config) override;
    [[nodiscard]] const PhysicsRegimeConfig& physics_regime() const override { return regime_; }

    void reset(uint64_t seed, std::span<float> obs_out) override;
    StepOutcome step(std::span<const float> action, std::span<float> obs_out) override;
    void capture_snapshot(SceneSnapshot& out) const override;

private:
    void write_observation(std::span<float> obs_out) const;

    PhysicsRegimeConfig regime_;
    JoltPhysicsBackend physics_;
    std::mt19937_64 rng_{42};

    BodyHandle floor_body_ = 0;
    BodyHandle ramp_body_ = 0;
    BodyHandle rover_body_ = 0;
    BodyHandle block_body_ = 0;

    std::array<float, 3> goal_pos_{0.0f, 0.30f, 3.2f};
    float prev_block_goal_dist_ = 0.0f;
    float prev_rover_block_dist_ = 0.0f;
    float active_lateral_grip_ = 10.0f;
    float active_aero_drag_ = 0.0f;
    float active_vel_friction_slope_ = 0.0f;

    uint64_t step_count_ = 0;
    double sim_time_ = 0.0;
};

} // namespace rt
