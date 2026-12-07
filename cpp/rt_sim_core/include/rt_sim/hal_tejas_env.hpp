#pragma once

#include "rt_sim/env.hpp"
#include "rt_sim/jolt_backend.hpp"

#include <array>
#include <cstdint>
#include <random>

namespace rt {

// Command flags for HalTejasFlight3DEnv::set_command_flag
namespace TejasCommandFlag {
inline constexpr int LandingCommand = 0;       // 0.0 = takeoff/cruise, 1.0 = command landing
inline constexpr int AutoLandingTrigger = 1;   // 1.0 = auto-trigger in training, 0.0 = wait for Studio button
inline constexpr int MixedApproachSpawns = 2;  // 1.0 = 25% direct approach spawns during training
} // namespace TejasCommandFlag

// 6-DOF Jolt rigid-body flight dynamics environment for the HAL Tejas delta-wing fighter jet.
// Supports ground roll, takeoff rotation, climb/cruise, glideslope approach/flare, touchdown,
// wheel braking rollout, 3D steady wind + Stage 2 Dryden-style turbulence gusts, air drag,
// ground friction, and gravity.
//
// Raw Observation (26-D, SI units, RH Y-up, +Z forward nose):
//   [0..2]   jet position (x_m, y_agl_m, z_km = z_m / 1000.0)
//   [3..6]   jet canonical quaternion (qx, qy, qz, qw), w >= 0
//   [7..9]   jet world linear velocity (vx, vy, vz) m/s
//   [10..12] jet world angular velocity (wx, wy, wz) rad/s
//   [13..15] instantaneous 3D wind vector (wind_x, wind_y, wind_z) m/s
//   [16..20] aero telemetry (airspeed_mps, aoa_rad, sideslip_rad, vertical_speed_mps, on_ground)
//   [21..25] mission signals (landing_cmd, target_alt_m, target_speed_mps, centerline_err_m, phase_norm)
//
// Action (4-D in [-1, 1]):
//   [0] throttle (-1 -> 0% / wheel brakes on ground when landing_cmd=1, +1 -> 100% afterburner)
//   [1] pitch elevator (+1 = nose up, -1 = nose down)
//   [2] roll aileron (+1 = roll right, -1 = roll left)
//   [3] yaw rudder / nosewheel steering (+1 = yaw right, -1 = yaw left)
class HalTejasFlight3DEnv final : public IEnvironment {
public:
    explicit HalTejasFlight3DEnv(const PhysicsRegimeConfig& regime = PhysicsRegimeConfig::make_nominal());

    [[nodiscard]] EnvSpec spec() const override;
    void set_physics_regime(const PhysicsRegimeConfig& config) override;
    [[nodiscard]] const PhysicsRegimeConfig& physics_regime() const override { return regime_; }

    void reset(uint64_t seed, std::span<float> obs_out) override;
    StepOutcome step(std::span<const float> action, std::span<float> obs_out) override;
    void set_command_flag(int flag_id, float value) override;

    void capture_snapshot(SceneSnapshot& out) const override;

private:
    void compute_wind(double sim_time, std::array<float, 3>& wind_out) const noexcept;
    void write_observation(
        const BodyPose& pose,
        const std::array<float, 3>& wind,
        float airspeed,
        float aoa_rad,
        float sideslip_rad,
        bool on_ground,
        std::span<float> obs_out) const;

    PhysicsRegimeConfig regime_{};
    JoltPhysicsBackend physics_{};
    std::mt19937_64 rng_{};

    BodyHandle runway_body_ = 0;
    BodyHandle jet_body_ = 0;

    // Active per-episode randomized / live-overridden physical parameters
    float active_mass_kg_ = 8500.0f;
    float active_air_density_ = 1.225f;
    float active_drag_scale_ = 1.0f;
    float active_ground_friction_ = 0.60f;
    std::array<float, 3> active_base_wind_{0.0f, 0.0f, 0.0f};
    float active_gust_std_ = 0.0f;
    std::array<float, 3> gust_phase_{0.0f, 0.0f, 0.0f};

    // Mission & flight phase state
    bool auto_landing_trigger_ = true;
    bool mixed_approach_spawns_ = true;
    bool landing_cmd_ = false;
    bool has_taken_off_ = false;
    bool touched_down_after_cmd_ = false;
    bool landed_stopped_ = false;
    int airborne_steps_ = 0;
    int auto_trigger_airborne_steps_ = 300;
    float target_cruise_alt_m_ = 60.0f;
    float target_cruise_speed_mps_ = 85.0f;
    std::array<float, 4> prev_action_{0.0f, 0.0f, 0.0f, 0.0f};

    // Cached latest telemetry for observation & snapshot
    std::array<float, 3> last_wind_{0.0f, 0.0f, 0.0f};
    float last_airspeed_ = 0.0f;
    float last_aoa_rad_ = 0.0f;
    float last_sideslip_rad_ = 0.0f;
    bool last_on_ground_ = true;
    int flight_phase_ = 0; // 0=GroundRoll, 1=Climb, 2=Cruise, 3=Approach/Flare, 4=RolloutBrake, 5=Landed

    uint64_t step_count_ = 0;
    double sim_time_ = 0.0;
};

} // namespace rt
