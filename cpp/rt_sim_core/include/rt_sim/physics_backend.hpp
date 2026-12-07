#pragma once

#include "rt_sim/types.hpp"

#include <cstdint>
#include <string>

namespace rt {

enum class PhysicsRegime : uint8_t {
    Nominal = 0,      // Stage 1: fast idealized physics
    HighFidelity = 1  // Stage 2: multi-substep, nonlinear drag/friction, compliance, domain randomization
};

struct PhysicsRegimeConfig {
    PhysicsRegime regime = PhysicsRegime::Nominal;
    float dt_sec = 1.0f / 60.0f;
    int collision_substeps = 1;
    float gravity_y = -9.81f;

    // Surface & fluid parameters
    float base_friction = 0.60f;
    float base_restitution = 0.05f;
    float linear_damping = 0.02f;
    float angular_damping = 0.05f;
    float aero_drag_coeff = 0.0f;           // Quadratic air drag F = -c * |v| * v (Rover)
    float lateral_grip_coeff = 8.0f;        // Rover tire lateral grip damping
    float velocity_friction_slope = 0.0f;   // Stage 2 velocity-dependent friction dropoff
    float terrain_tilt_rad = 0.0f;          // Subtle Stage 2 floor slope perturbation

    // Atmospheric & 6-DOF aerodynamic parameters (used by HalTejasFlight3D)
    float air_density = 1.225f;             // ISA sea-level air density (kg/m^3)
    float aero_drag_scale = 1.0f;           // Multiplier on parasitic + induced aerodynamic drag
    float wind_x = 0.0f;                    // Steady crosswind (+X, m/s)
    float wind_y = 0.0f;                    // Steady vertical wind (+Y, m/s)
    float wind_z = 0.0f;                    // Steady tailwind (+Z) / headwind (-Z) (m/s)
    float wind_gust_std = 0.0f;             // Stage 2 turbulence gust amplitude (m/s)

    // Seeded per-episode domain randomization (active when enable_domain_randomization == true)
    bool enable_domain_randomization = false;
    float mass_scale_min = 1.0f;
    float mass_scale_max = 1.0f;
    float friction_scale_min = 1.0f;
    float friction_scale_max = 1.0f;
    float com_offset_max_m = 0.0f;

    static PhysicsRegimeConfig make_nominal() noexcept {
        PhysicsRegimeConfig cfg{};
        cfg.regime = PhysicsRegime::Nominal;
        cfg.dt_sec = 1.0f / 60.0f;
        cfg.collision_substeps = 1;
        cfg.base_friction = 0.60f;
        cfg.base_restitution = 0.05f;
        cfg.linear_damping = 0.02f;
        cfg.angular_damping = 0.05f;
        cfg.aero_drag_coeff = 0.0f;
        cfg.lateral_grip_coeff = 10.0f;
        cfg.velocity_friction_slope = 0.0f;
        cfg.terrain_tilt_rad = 0.0f;
        cfg.air_density = 1.225f;
        cfg.aero_drag_scale = 1.0f;
        cfg.wind_x = 0.0f;
        cfg.wind_y = 0.0f;
        cfg.wind_z = 0.0f;
        cfg.wind_gust_std = 0.0f;
        cfg.enable_domain_randomization = false;
        return cfg;
    }

    static PhysicsRegimeConfig make_high_fidelity(bool randomize = true) noexcept {
        PhysicsRegimeConfig cfg{};
        cfg.regime = PhysicsRegime::HighFidelity;
        cfg.dt_sec = 1.0f / 60.0f;
        cfg.collision_substeps = 4;
        cfg.base_friction = 0.48f;
        cfg.base_restitution = 0.14f;
        cfg.linear_damping = 0.08f;
        cfg.angular_damping = 0.12f;
        cfg.aero_drag_coeff = 0.35f;
        cfg.lateral_grip_coeff = 5.5f;
        cfg.velocity_friction_slope = 0.15f;
        cfg.terrain_tilt_rad = 0.035f; // ~2 degrees gentle slope
        cfg.air_density = 1.225f;
        cfg.aero_drag_scale = 1.15f;
        cfg.wind_x = 3.0f;
        cfg.wind_y = 0.0f;
        cfg.wind_z = -4.0f;
        cfg.wind_gust_std = 3.5f;
        cfg.enable_domain_randomization = randomize;
        cfg.mass_scale_min = 0.85f;
        cfg.mass_scale_max = 1.20f;
        cfg.friction_scale_min = 0.70f;
        cfg.friction_scale_max = 1.30f;
        cfg.com_offset_max_m = 0.04f;
        return cfg;
    }
};

struct BodyDesc {
    PrimitiveType shape = PrimitiveType::Box;
    Vec3 half_extents{0.5f, 0.5f, 0.5f};
    Vec3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{0.0f, 0.0f, 0.0f, 1.0f};
    Vec3 com_offset{0.0f, 0.0f, 0.0f};
    float mass = 1.0f;
    float friction = 0.6f;
    float restitution = 0.05f;
    float linear_damping = 0.02f;
    float angular_damping = 0.05f;
    bool is_static = false;
    bool allow_sleep = false;
    bool enable_collisions = true;
    uint8_t allowed_dofs_mask = 0x3F; // bits 0..2: TX,TY,TZ; bits 3..5: RX,RY,RZ
    std::string label{};
};

struct HingeJointDesc {
    uint32_t body1 = 0;
    uint32_t body2 = 0;
    Vec3 world_point{0.0f, 0.0f, 0.0f};
    Vec3 hinge_axis{0.0f, 0.0f, 1.0f};
    Vec3 normal_axis{0.0f, 1.0f, 0.0f};
};

struct SliderJointDesc {
    uint32_t body1 = 0;
    uint32_t body2 = 0;
    Vec3 slider_axis{1.0f, 0.0f, 0.0f};
    float limits_min = -2.4f;
    float limits_max = 2.4f;
};

using BodyHandle = uint32_t;

class IPhysicsBackend {
public:
    virtual ~IPhysicsBackend() = default;

    virtual void reset_world(const PhysicsRegimeConfig& config) = 0;
    virtual void set_gravity(float gravity_y) = 0;
    virtual BodyHandle create_body(const BodyDesc& desc) = 0;
    virtual void add_hinge_joint(const HingeJointDesc& desc) = 0;
    virtual void add_slider_joint(const SliderJointDesc& desc) = 0;

    virtual void set_body_state(BodyHandle handle, Vec3 pos, Quat rot, Vec3 lin_vel, Vec3 ang_vel) = 0;
    virtual void apply_force(BodyHandle handle, Vec3 force) = 0;
    virtual void apply_torque(BodyHandle handle, Vec3 torque) = 0;

    virtual void step(float dt_sec, int substeps) = 0;

    [[nodiscard]] virtual BodyPose get_body_pose(BodyHandle handle) const = 0;
    virtual void collect_snapshot(uint64_t step_index, double sim_time_sec, SceneSnapshot& out) const = 0;
};

} // namespace rt
