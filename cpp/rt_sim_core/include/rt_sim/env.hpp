#pragma once

#include "rt_sim/physics_backend.hpp"
#include "rt_sim/types.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace rt {

struct EnvSpec {
    std::string name;
    int obs_dim = 0;
    int act_dim = 0;
    int max_steps = 500;
    float dt_sec = 1.0f / 60.0f;
};

struct StepOutcome {
    float reward = 0.0f;
    bool terminated = false;
    bool truncated = false;
};

class IEnvironment {
public:
    virtual ~IEnvironment() = default;

    [[nodiscard]] virtual EnvSpec spec() const = 0;
    virtual void set_physics_regime(const PhysicsRegimeConfig& config) = 0;
    [[nodiscard]] virtual const PhysicsRegimeConfig& physics_regime() const = 0;

    virtual void reset(uint64_t seed, std::span<float> obs_out) = 0;
    virtual StepOutcome step(std::span<const float> action, std::span<float> obs_out) = 0;

    // Optional interactive/mission command hook (e.g., landing_cmd for HalTejasFlight3D)
    virtual void set_command_flag(int /*flag_id*/, float /*value*/) {}

    virtual void capture_snapshot(SceneSnapshot& out) const = 0;
};

enum class EnvKind : uint8_t {
    CartPole3D = 0,
    RoverPusher3D = 1,
    HalTejasFlight3D = 2
};

std::unique_ptr<IEnvironment> create_environment(
    EnvKind kind,
    const PhysicsRegimeConfig& regime = PhysicsRegimeConfig::make_nominal());

} // namespace rt
