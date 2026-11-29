#pragma once

#include "rt_sim/env.hpp"
#include "rt_sim/jolt_backend.hpp"

#include <random>

namespace rt {

class CartPole3DEnv final : public IEnvironment {
public:
    explicit CartPole3DEnv(const PhysicsRegimeConfig& regime = PhysicsRegimeConfig::make_nominal());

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

    BodyHandle rail_body_ = 0;
    BodyHandle cart_body_ = 0;
    BodyHandle pole_body_ = 0;

    uint64_t step_count_ = 0;
    double sim_time_ = 0.0;
    float pole_half_length_ = 0.5f;
    float active_force_scale_ = 35.0f;
};

} // namespace rt
