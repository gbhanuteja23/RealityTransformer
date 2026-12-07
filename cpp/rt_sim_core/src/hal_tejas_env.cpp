#include "rt_sim/hal_tejas_env.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rt {

namespace {

// Real-world HAL Tejas Mk1A physical constants (SI units, matching hal_tejas/scene.gltf)
constexpr float kBaseMassKg = 8500.0f;        // Takeoff gross mass (kg)
constexpr float kWingAreaM2 = 38.4f;          // Delta wing planform area (m^2)
constexpr float kWingSpanM = 8.20f;           // Wingspan (m)
constexpr float kMeanChordM = 4.60f;          // Mean aerodynamic chord (m)
constexpr float kMaxThrustN = 84000.0f;       // GE F404-IN20 afterburner class (N)
constexpr float kCgHeightM = 1.55f;           // Landing gear contact height to CG (m)

// 4,500 m extended airbase runway corridor along +Z
constexpr float kRunwayHalfWidthM = 24.0f;    // 48 m wide paved runway
constexpr float kRunwayStartZ = -120.0f;
constexpr float kRunwayEndZ = 4380.0f;
constexpr float kRunwayCenterZ = 0.5f * (kRunwayStartZ + kRunwayEndZ);
constexpr float kRunwayHalfLengthM = 0.5f * (kRunwayEndZ - kRunwayStartZ);

constexpr float kPi = 3.14159265359f;

std::array<float, 3> rotate_vec_by_quat(const std::array<float, 4>& q, const std::array<float, 3>& v) noexcept {
    const float qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    const float tx = 2.0f * (qy * v[2] - qz * v[1]);
    const float ty = 2.0f * (qz * v[0] - qx * v[2]);
    const float tz = 2.0f * (qx * v[1] - qy * v[0]);
    return {
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx)
    };
}

std::array<float, 3> rotate_vec_by_quat_inv(const std::array<float, 4>& q, const std::array<float, 3>& v) noexcept {
    const std::array<float, 4> q_conj{-q[0], -q[1], -q[2], q[3]};
    return rotate_vec_by_quat(q_conj, v);
}

Quat quat_from_pitch_roll_yaw(float pitch_up_rad, float roll_right_rad, float yaw_left_rad) noexcept {
    // RH Y-up (+Z nose, +Y up, +X port):
    //   pitch_up -> rotation around -X
    //   roll_right -> rotation around +Z
    //   yaw_left -> rotation around +Y
    const float hp = 0.5f * (-pitch_up_rad);
    const float hr = 0.5f * roll_right_rad;
    const float hy = 0.5f * yaw_left_rad;

    const float sp = std::sin(hp), cp = std::cos(hp);
    const float sr = std::sin(hr), cr = std::cos(hr);
    const float sy = std::sin(hy), cy = std::cos(hy);

    // q = q_y * q_x * q_z
    const float qw = cy * cp * cr + sy * sp * sr;
    const float qx = cy * sp * cr + sy * cp * sr;
    const float qy = sy * cp * cr - cy * sp * sr;
    const float qz = cy * cp * sr - sy * sp * cr;
    return Quat{qx, qy, qz, qw}.canonicalized();
}

void extract_attitude_rad(
    const std::array<float, 4>& q,
    float& pitch_up_rad,
    float& roll_right_rad,
    float& yaw_left_rad) noexcept {
    const auto fwd = rotate_vec_by_quat(q, {0.0f, 0.0f, 1.0f});
    const auto port = rotate_vec_by_quat(q, {1.0f, 0.0f, 0.0f});
    const auto up = rotate_vec_by_quat(q, {0.0f, 1.0f, 0.0f});

    pitch_up_rad = std::asin(std::clamp(fwd[1], -1.0f, 1.0f));
    // Positive roll right lifts port (+X) wing up (+Y)
    roll_right_rad = std::atan2(port[1], std::max(0.01f, up[1]));
    if (up[1] < 0.0f) {
        roll_right_rad = std::atan2(port[1], up[1]);
    }
    yaw_left_rad = std::atan2(fwd[0], fwd[2]);
}

} // namespace

HalTejasFlight3DEnv::HalTejasFlight3DEnv(const PhysicsRegimeConfig& regime)
    : regime_(regime) {}

EnvSpec HalTejasFlight3DEnv::spec() const {
    return EnvSpec{
        "hal_tejas3d",
        26,
        4,
        1800, // 30 seconds at 60 Hz
        regime_.dt_sec
    };
}

void HalTejasFlight3DEnv::set_physics_regime(const PhysicsRegimeConfig& config) {
    regime_ = config;
    // Apply live environment parameter updates immediately (for Studio sliders)
    active_air_density_ = std::clamp(regime_.air_density, 0.3f, 2.5f);
    active_drag_scale_ = std::clamp(regime_.aero_drag_scale, 0.1f, 4.0f);
    active_ground_friction_ = std::clamp(regime_.base_friction, 0.05f, 2.0f);
    active_base_wind_ = {regime_.wind_x, regime_.wind_y, regime_.wind_z};
    active_gust_std_ = std::max(0.0f, regime_.wind_gust_std);
    physics_.set_gravity(regime_.gravity_y);
}

void HalTejasFlight3DEnv::set_command_flag(int flag_id, float value) {
    const bool enabled = (value >= 0.5f);
    if (flag_id == TejasCommandFlag::LandingCommand) {
        landing_cmd_ = enabled;
        if (!landing_cmd_) {
            // Allow clean go-around if user un-commands landing
            touched_down_after_cmd_ = false;
            landed_stopped_ = false;
        }
    } else if (flag_id == TejasCommandFlag::AutoLandingTrigger) {
        auto_landing_trigger_ = enabled;
        if (!auto_landing_trigger_) {
            mixed_approach_spawns_ = false;
        }
    } else if (flag_id == TejasCommandFlag::MixedApproachSpawns) {
        mixed_approach_spawns_ = enabled;
    }
}

void HalTejasFlight3DEnv::compute_wind(double sim_time, std::array<float, 3>& wind_out) const noexcept {
    wind_out = active_base_wind_;
    if (active_gust_std_ > 1e-4f) {
        const float t = static_cast<float>(sim_time);
        // Smooth deterministic multi-harmonic Dryden-like turbulence gust field
        const float gx = 0.65f * std::sin(0.95f * t + gust_phase_[0]) +
                         0.35f * std::sin(2.35f * t + 1.7f * gust_phase_[0]);
        const float gy = 0.45f * std::sin(1.25f * t + gust_phase_[1]) +
                         0.25f * std::sin(2.90f * t + 1.3f * gust_phase_[1]);
        const float gz = 0.65f * std::sin(0.80f * t + gust_phase_[2]) +
                         0.35f * std::sin(2.10f * t + 1.9f * gust_phase_[2]);
        wind_out[0] += active_gust_std_ * gx;
        wind_out[1] += active_gust_std_ * 0.40f * gy;
        wind_out[2] += active_gust_std_ * gz;
    }
}

void HalTejasFlight3DEnv::reset(uint64_t seed, std::span<float> obs_out) {
    if (obs_out.size() < 26) {
        throw std::invalid_argument("HalTejasFlight3DEnv::reset expects obs_out size >= 26");
    }

    rng_.seed(seed);
    step_count_ = 0;
    sim_time_ = 0.0;
    prev_action_ = {0.0f, 0.0f, 0.0f, 0.0f};

    float mass_scale = 1.0f;
    float friction_scale = 1.0f;
    float air_density_scale = 1.0f;
    Vec3 com_offset{0.0f, 0.0f, 0.0f};

    active_base_wind_ = {regime_.wind_x, regime_.wind_y, regime_.wind_z};
    active_gust_std_ = std::max(0.0f, regime_.wind_gust_std);
    active_drag_scale_ = std::clamp(regime_.aero_drag_scale, 0.1f, 4.0f);

    if (regime_.enable_domain_randomization) {
        std::uniform_real_distribution<float> m_dist(regime_.mass_scale_min, regime_.mass_scale_max);
        std::uniform_real_distribution<float> f_dist(regime_.friction_scale_min, regime_.friction_scale_max);
        std::uniform_real_distribution<float> rho_dist(0.92f, 1.08f);
        std::uniform_real_distribution<float> wx_dist(-7.0f, 7.0f);
        std::uniform_real_distribution<float> wz_dist(-8.0f, 5.0f);
        std::uniform_real_distribution<float> c_dist(-regime_.com_offset_max_m, regime_.com_offset_max_m);
        mass_scale = m_dist(rng_);
        friction_scale = f_dist(rng_);
        air_density_scale = rho_dist(rng_);
        active_base_wind_[0] = wx_dist(rng_);
        active_base_wind_[1] = 0.0f;
        active_base_wind_[2] = wz_dist(rng_);
        com_offset = {c_dist(rng_), 0.0f, c_dist(rng_) * 2.0f};
    }

    std::uniform_real_distribution<float> phase_dist(0.0f, 2.0f * kPi);
    gust_phase_ = {phase_dist(rng_), phase_dist(rng_), phase_dist(rng_)};

    active_mass_kg_ = kBaseMassKg * mass_scale;
    active_air_density_ = std::clamp(regime_.air_density * air_density_scale, 0.3f, 2.5f);
    active_ground_friction_ = std::clamp(regime_.base_friction * friction_scale, 0.08f, 2.0f);

    // Randomize automatic landing trigger timing during RL training (3.5s - 6.5s of flight)
    std::uniform_int_distribution<int> trig_dist(210, 390);
    auto_trigger_airborne_steps_ = trig_dist(rng_);
    target_cruise_alt_m_ = 60.0f;
    target_cruise_speed_mps_ = 85.0f;

    physics_.reset_world(regime_);

    // Extended static airbase runway + airfield ground slab
    BodyDesc runway{};
    runway.shape = PrimitiveType::Box;
    runway.half_extents = {300.0f, 0.50f, kRunwayHalfLengthM + 200.0f};
    runway.position = {0.0f, -0.50f, kRunwayCenterZ};
    runway.friction = 0.02f; // Low Jolt contact friction; explicit tricycle gear tire friction handles rolling/lateral/braking cleanly
    runway.restitution = 0.02f;
    runway.is_static = true;
    runway.label = "airbase_runway";
    runway_body_ = physics_.create_body(runway);

    // Decide whether this training episode starts on the runway (75%) or on final approach (25%)
    bool spawn_on_approach = false;
    if (auto_landing_trigger_ && mixed_approach_spawns_) {
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        spawn_on_approach = (u01(rng_) < 0.25f);
    }

    Vec3 init_pos{0.0f, kCgHeightM + 0.02f, 0.0f};
    Quat init_rot{0.0f, 0.0f, 0.0f, 1.0f};
    Vec3 init_vel{0.0f, 0.0f, 0.0f};

    if (spawn_on_approach) {
        std::uniform_real_distribution<float> x_dist(-6.0f, 6.0f);
        std::uniform_real_distribution<float> y_dist(42.0f, 72.0f);
        std::uniform_real_distribution<float> z_dist(1100.0f, 1650.0f);
        std::uniform_real_distribution<float> vz_dist(68.0f, 86.0f);
        init_pos = {x_dist(rng_), y_dist(rng_) + kCgHeightM, z_dist(rng_)};
        init_rot = quat_from_pitch_roll_yaw(0.06f, 0.0f, 0.0f);
        init_vel = {0.0f, -1.5f, vz_dist(rng_)};
        landing_cmd_ = true;
        has_taken_off_ = true;
        airborne_steps_ = auto_trigger_airborne_steps_;
        flight_phase_ = 3;
    } else {
        // Fresh runway threshold start (always used in Studio when auto_landing_trigger == false)
        if (auto_landing_trigger_) {
            std::uniform_real_distribution<float> x_jit(-1.0f, 1.0f);
            init_pos.x = x_jit(rng_);
        }
        landing_cmd_ = false;
        has_taken_off_ = false;
        airborne_steps_ = 0;
        flight_phase_ = 0;
    }

    touched_down_after_cmd_ = false;
    landed_stopped_ = false;

    // Dynamic HAL Tejas 6-DOF rigid body
    // Collider uses the tricycle landing gear wheelbase/track footprint (3.6m track x 2.9m wheelbase)
    // so the jet pivots cleanly around its main gear during takeoff rotation & landing flare!
    BodyDesc jet{};
    jet.shape = PrimitiveType::Box;
    jet.half_extents = {1.80f, kCgHeightM, 1.45f};
    jet.position = init_pos;
    jet.rotation = init_rot;
    jet.com_offset = com_offset;
    jet.mass = active_mass_kg_;
    jet.friction = 0.02f;
    jet.restitution = 0.02f;
    jet.linear_damping = 0.005f;
    jet.angular_damping = 0.04f;
    jet.is_static = false;
    jet.allow_sleep = false;
    jet.label = "hal_tejas";
    jet_body_ = physics_.create_body(jet);
    physics_.set_body_state(jet_body_, init_pos, init_rot, init_vel, {0.0f, 0.0f, 0.0f});

    const BodyPose pose = physics_.get_body_pose(jet_body_);
    compute_wind(sim_time_, last_wind_);
    const std::array<float, 3> v_air_world{
        pose.lin_vel[0] - last_wind_[0],
        pose.lin_vel[1] - last_wind_[1],
        pose.lin_vel[2] - last_wind_[2]
    };
    const auto v_air_body = rotate_vec_by_quat_inv(pose.quat, v_air_world);
    last_airspeed_ = std::sqrt(
        v_air_body[0] * v_air_body[0] +
        v_air_body[1] * v_air_body[1] +
        v_air_body[2] * v_air_body[2]);
    last_aoa_rad_ = std::atan2(-v_air_body[1], std::max(v_air_body[2], 1.0f));
    last_sideslip_rad_ = std::atan2(v_air_body[0], std::max(v_air_body[2], 1.0f));
    last_on_ground_ = (pose.pos[1] <= kCgHeightM + 0.20f);

    write_observation(pose, last_wind_, last_airspeed_, last_aoa_rad_, last_sideslip_rad_, last_on_ground_, obs_out);
}

StepOutcome HalTejasFlight3DEnv::step(std::span<const float> action, std::span<float> obs_out) {
    if (action.size() < 4) {
        throw std::invalid_argument("HalTejasFlight3DEnv::step expects action size >= 4");
    }
    if (obs_out.size() < 26) {
        throw std::invalid_argument("HalTejasFlight3DEnv::step expects obs_out size >= 26");
    }

    const float u_thr_raw = std::clamp(action[0], -1.0f, 1.0f);
    const float u_pitch = std::clamp(action[1], -1.0f, 1.0f); // +1 = nose up
    const float u_roll = std::clamp(action[2], -1.0f, 1.0f);  // +1 = roll right
    const float u_yaw = std::clamp(action[3], -1.0f, 1.0f);   // +1 = yaw right

    const float throttle01 = 0.5f * (u_thr_raw + 1.0f);

    const BodyPose pre_pose = physics_.get_body_pose(jet_body_);
    const float pre_alt_agl = std::max(0.0f, pre_pose.pos[1] - kCgHeightM);
    const bool pre_on_ground = (pre_alt_agl <= 0.22f);

    compute_wind(sim_time_, last_wind_);

    // Air-relative velocity in body frame (+Z nose, +Y up, +X port wing)
    const std::array<float, 3> v_air_world{
        pre_pose.lin_vel[0] - last_wind_[0],
        pre_pose.lin_vel[1] - last_wind_[1],
        pre_pose.lin_vel[2] - last_wind_[2]
    };
    const auto v_air_body = rotate_vec_by_quat_inv(pre_pose.quat, v_air_world);
    const auto omega_body = rotate_vec_by_quat_inv(pre_pose.quat, pre_pose.ang_vel);
    const auto v_ground_body = rotate_vec_by_quat_inv(pre_pose.quat, pre_pose.lin_vel);

    const float airspeed_sq =
        v_air_body[0] * v_air_body[0] +
        v_air_body[1] * v_air_body[1] +
        v_air_body[2] * v_air_body[2];
    const float airspeed = std::sqrt(airspeed_sq);
    const float v_fwd_eff = std::max(v_air_body[2], 1.0f);
    const float aoa = std::clamp(std::atan2(-v_air_body[1], v_fwd_eff), -0.85f, 0.85f);
    const float sideslip = std::clamp(std::atan2(v_air_body[0], v_fwd_eff), -0.85f, 0.85f);

    // 1. Dynamic pressure & delta-wing lift / drag polars
    const float q_dyn = 0.5f * active_air_density_ * airspeed_sq;
    const float qS = q_dyn * kWingAreaM2;

    // Delta-wing C_L(alpha) with vortex lift & smooth stall rolloff beyond ~27.5 deg
    constexpr float kCl0 = 0.14f;
    constexpr float kClAlpha = 3.20f;
    constexpr float kAlphaStall = 0.48f;
    float cl = kCl0 + kClAlpha * aoa;
    if (std::abs(aoa) > kAlphaStall) {
        const float excess = std::min(std::abs(aoa) - kAlphaStall, 0.5f);
        const float stall_factor = std::max(0.25f, std::cos(excess * 2.4f));
        cl *= stall_factor;
    }
    cl = std::clamp(cl, -1.1f, 1.55f);

    // Ground effect lift enhancement near runway surface (delta wings have strong ground effect)
    const float ground_effect = 1.0f + 0.25f * std::exp(-pre_alt_agl / 4.2f);
    cl *= ground_effect;

    // Parasitic + induced + sideslip drag (+ speedbrake drag during landing braking)
    const float brake_cmd = (landing_cmd_ && pre_on_ground && u_thr_raw < -0.15f)
                                ? std::clamp((-u_thr_raw - 0.15f) / 0.85f, 0.0f, 1.0f)
                                : 0.0f;
    const float speedbrake_cd = (landing_cmd_ && u_thr_raw < -0.25f) ? 0.08f : 0.0f;
    const float cd = active_drag_scale_ * (0.024f + 0.14f * cl * cl + 0.25f * sideslip * sideslip + speedbrake_cd);
    const float cy_side = -0.75f * sideslip; // Side force opposes positive sideslip (+X)

    // Aerodynamic forces in body frame:
    // Lift along +Y_body (tilted slightly by AoA), Drag opposing air-relative velocity
    std::array<float, 3> aero_force_body{0.0f, 0.0f, 0.0f};
    if (airspeed > 0.5f) {
        const float inv_v = 1.0f / airspeed;
        const float drag_mag = qS * cd;
        aero_force_body[0] = -drag_mag * (v_air_body[0] * inv_v) + qS * cy_side;
        aero_force_body[1] = -drag_mag * (v_air_body[1] * inv_v) + qS * cl;
        aero_force_body[2] = -drag_mag * (v_air_body[2] * inv_v);
    }

    // 2. Engine thrust along body +Z (cut thrust smoothly when braking on runway)
    const float effective_throttle = (landing_cmd_ && pre_on_ground && u_thr_raw < -0.15f) ? 0.0f : throttle01;
    const float thrust_n = effective_throttle * kMaxThrustN;
    aero_force_body[2] += thrust_n;

    // 3. Tricycle landing gear contact forces (rolling resistance, lateral tire grip, hydraulic wheel brakes)
    const float weight_n = active_mass_kg_ * std::abs(regime_.gravity_y);
    const float normal_load_n = pre_on_ground ? std::max(0.0f, weight_n - std::max(0.0f, aero_force_body[1])) : 0.0f;
    std::array<float, 3> gear_force_body{0.0f, 0.0f, 0.0f};
    std::array<float, 3> gear_torque_body{0.0f, 0.0f, 0.0f};

    if (pre_on_ground && normal_load_n > 1.0f) {
        const float fwd_speed = v_ground_body[2];
        const float lat_speed = v_ground_body[0];

        // Rolling resistance + hydraulic wheel brakes
        const float mu_roll = 0.025f * (0.4f + active_ground_friction_);
        const float mu_brake = 0.72f * active_ground_friction_ * brake_cmd;
        const float total_long_friction_n = (mu_roll + mu_brake) * normal_load_n;
        if (std::abs(fwd_speed) > 0.05f) {
            const float sign_v = (fwd_speed > 0.0f) ? 1.0f : -1.0f;
            // Smooth viscous ramp near zero speed to prevent jitter
            const float smooth = std::min(1.0f, std::abs(fwd_speed) / 1.5f);
            gear_force_body[2] = -sign_v * total_long_friction_n * smooth;
        }

        // Lateral tire cornering grip (keeps jet tracking straight down runway without ice-skating)
        const float max_lat_force = 0.95f * active_ground_friction_ * normal_load_n;
        const float desired_lat = -lat_speed * active_mass_kg_ * 4.5f;
        gear_force_body[0] = std::clamp(desired_lat, -max_lat_force, max_lat_force);

        // Nosewheel steering torque at low-to-medium taxi/rollout speeds (u_yaw > 0 = yaw right = -Y torque)
        const float steer_eff = std::clamp(std::abs(fwd_speed) / 25.0f, 0.0f, 1.0f) *
                                std::clamp(1.2f - std::abs(fwd_speed) / 70.0f, 0.2f, 1.0f);
        gear_torque_body[1] = -u_yaw * steer_eff * active_mass_kg_ * 5.0f;

        // Ground gear roll-leveling spring (prevents wingtip scraping from tiny crosswind bumps on ground)
        float p_rad = 0.0f, r_rad = 0.0f, y_rad = 0.0f;
        extract_attitude_rad(pre_pose.quat, p_rad, r_rad, y_rad);
        gear_torque_body[2] = (-r_rad * 120000.0f - omega_body[2] * 35000.0f);
    }

    // 4. 3-axis aerodynamic stability, rotational damping & control surface moments
    // Dynamic pressure floor gives realistic fly-by-wire/thrust-vector authority near low speed
    const float q_ctrl = std::max(q_dyn, 180.0f);
    const float v_damp = std::max(airspeed, 20.0f);

    // Pitch moment around body X:
    //   u_pitch > 0 (nose up) -> negative body-X torque
    //   alpha > 0 (nose up relative to airflow) -> static stability restores nose down (+X torque)
    //   omega_x damping resists pitch rate
    const float cm_static = -0.01f + 0.36f * aoa;
    const float cm_damp = -3.8f * (omega_body[0] * kMeanChordM) / (2.0f * v_damp);
    const float cm_ctrl = -0.78f * u_pitch;
    const float mx_aero = q_ctrl * kWingAreaM2 * kMeanChordM * (cm_static + cm_damp + cm_ctrl);

    // Roll moment around body Z:
    //   u_roll > 0 (roll right) -> positive body-Z torque
    //   dihedral stability (+sideslip -> roll right) + strong roll rate damping
    const float cl_beta = 0.14f * sideslip;
    const float cl_damp = -3.8f * (omega_body[2] * kWingSpanM) / (2.0f * v_damp);
    const float cl_ctrl = 0.36f * u_roll;
    const float mz_aero = q_ctrl * kWingAreaM2 * kWingSpanM * (cl_beta + cl_damp + cl_ctrl);

    // Yaw moment around body Y:
    //   u_yaw > 0 (yaw right) -> negative body-Y torque
    //   weathercock vertical tail stability (+sideslip -> yaw left = +Y torque)
    const float cn_beta = 0.38f * sideslip;
    const float cn_damp = -3.2f * (omega_body[1] * kWingSpanM) / (2.0f * v_damp);
    const float cn_ctrl = -0.22f * u_yaw;
    const float my_aero = q_ctrl * kWingAreaM2 * kWingSpanM * (cn_beta + cn_damp + cn_ctrl);

    const std::array<float, 3> total_force_body{
        aero_force_body[0] + gear_force_body[0],
        aero_force_body[1] + gear_force_body[1],
        aero_force_body[2] + gear_force_body[2]
    };
    const std::array<float, 3> total_torque_body{
        mx_aero + gear_torque_body[0],
        my_aero + gear_torque_body[1],
        mz_aero + gear_torque_body[2]
    };

    const auto total_force_world = rotate_vec_by_quat(pre_pose.quat, total_force_body);
    const auto total_torque_world = rotate_vec_by_quat(pre_pose.quat, total_torque_body);

    physics_.apply_force(jet_body_, {total_force_world[0], total_force_world[1], total_force_world[2]});
    physics_.apply_torque(jet_body_, {total_torque_world[0], total_torque_world[1], total_torque_world[2]});

    // Step Jolt deterministic physics
    physics_.step(regime_.dt_sec, regime_.collision_substeps);
    ++step_count_;
    sim_time_ += static_cast<double>(regime_.dt_sec);

    // Post-step state & telemetry
    const BodyPose post_pose = physics_.get_body_pose(jet_body_);
    const float alt_agl = std::max(0.0f, post_pose.pos[1] - kCgHeightM);
    const bool on_ground = (alt_agl <= 0.22f);
    const float vy = post_pose.lin_vel[1];
    const float ground_speed = std::sqrt(
        post_pose.lin_vel[0] * post_pose.lin_vel[0] +
        post_pose.lin_vel[2] * post_pose.lin_vel[2]);

    float pitch_rad = 0.0f, roll_rad = 0.0f, yaw_rad = 0.0f;
    extract_attitude_rad(post_pose.quat, pitch_rad, roll_rad, yaw_rad);

    compute_wind(sim_time_, last_wind_);
    const std::array<float, 3> post_v_air_w{
        post_pose.lin_vel[0] - last_wind_[0],
        post_pose.lin_vel[1] - last_wind_[1],
        post_pose.lin_vel[2] - last_wind_[2]
    };
    const auto post_v_air_b = rotate_vec_by_quat_inv(post_pose.quat, post_v_air_w);
    last_airspeed_ = std::sqrt(
        post_v_air_b[0] * post_v_air_b[0] +
        post_v_air_b[1] * post_v_air_b[1] +
        post_v_air_b[2] * post_v_air_b[2]);
    last_aoa_rad_ = std::clamp(std::atan2(-post_v_air_b[1], std::max(post_v_air_b[2], 1.0f)), -0.85f, 0.85f);
    last_sideslip_rad_ = std::clamp(std::atan2(post_v_air_b[0], std::max(post_v_air_b[2], 1.0f)), -0.85f, 0.85f);
    last_on_ground_ = on_ground;

    // Track liftoff & automatic training landing trigger
    if (!on_ground && alt_agl > 4.0f) {
        has_taken_off_ = true;
    }
    if (has_taken_off_ && !on_ground && alt_agl > 20.0f) {
        ++airborne_steps_;
    }
    if (auto_landing_trigger_ && !landing_cmd_ && has_taken_off_ &&
        airborne_steps_ >= auto_trigger_airborne_steps_) {
        landing_cmd_ = true;
    }

    // Determine flight phase
    if (!landing_cmd_) {
        if (on_ground) {
            flight_phase_ = 0; // Ground Roll / Takeoff
        } else if (alt_agl < target_cruise_alt_m_ - 10.0f) {
            flight_phase_ = 1; // Climb
        } else {
            flight_phase_ = 2; // Cruise
        }
    } else {
        if (!on_ground) {
            flight_phase_ = 3; // Approach & Flare
        } else if (ground_speed > 1.5f) {
            flight_phase_ = 4; // Rollout Braking
        } else {
            flight_phase_ = 5; // Landed & Stopped
        }
    }

    // Shaped command-conditioned reward
    const float abs_x = std::abs(post_pose.pos[0]);
    const float ctrl_smooth_pen =
        0.04f * ((u_thr_raw - prev_action_[0]) * (u_thr_raw - prev_action_[0]) +
                 (u_pitch - prev_action_[1]) * (u_pitch - prev_action_[1]) +
                 (u_roll - prev_action_[2]) * (u_roll - prev_action_[2]) +
                 (u_yaw - prev_action_[3]) * (u_yaw - prev_action_[3]));
    prev_action_ = {u_thr_raw, u_pitch, u_roll, u_yaw};

    const float wings_level_rew = std::exp(-6.0f * roll_rad * roll_rad);
    const float heading_rew = std::exp(-5.0f * yaw_rad * yaw_rad);
    const float centerline_rew = std::exp(-0.008f * abs_x * abs_x);

    float reward = 0.0f;
    bool terminated = false;

    if (!landing_cmd_) {
        // Phase 0/1/2: Takeoff -> Climb -> Level Cruise
        if (!has_taken_off_ && on_ground) {
            // Accelerate cleanly down runway centerline, rotate smoothly past 55 m/s
            const float speed_prog = std::clamp(post_pose.lin_vel[2] / 68.0f, -0.5f, 1.2f);
            const float rot_bonus = (last_airspeed_ > 56.0f) ? 0.6f * std::clamp(pitch_rad / 0.20f, 0.0f, 1.2f) : 0.0f;
            reward += 1.4f * speed_prog + 0.6f * centerline_rew + 0.4f * heading_rew + rot_bonus;
        } else {
            // Airborne climb & cruise tracking
            const float alt_err = std::abs(alt_agl - target_cruise_alt_m_);
            const float alt_rew = std::exp(-0.0008f * alt_err * alt_err);
            const float spd_err = std::abs(last_airspeed_ - target_cruise_speed_mps_);
            const float spd_rew = std::exp(-0.0025f * spd_err * spd_err);
            const float climb_rew = (alt_agl < target_cruise_alt_m_ - 5.0f)
                                        ? 0.6f * std::clamp(vy / 10.0f, -1.0f, 1.2f)
                                        : 0.4f * std::exp(-0.08f * vy * vy);
            reward += 1.6f * alt_rew + 1.0f * spd_rew + climb_rew +
                      0.8f * wings_level_rew + 0.6f * centerline_rew + 0.4f * heading_rew;
            if (!pre_on_ground && alt_agl > 5.0f && airborne_steps_ == 1) {
                reward += 40.0f; // Liftoff milestone bonus
            }
        }
    } else {
        // Phase 3/4/5: Commanded Glideslope Approach -> Flare -> Touchdown -> Rollout Stop
        if (!on_ground) {
            // Target sink rate flares smoothly from -7.0 m/s at cruise down to -0.8 m/s at runway contact
            const float target_vy = -std::clamp(0.18f * alt_agl + 0.45f, 0.7f, 7.0f);
            const float vy_err = vy - target_vy;
            const float glide_rew = std::exp(-0.18f * vy_err * vy_err);

            // Target approach airspeed slows toward 60 m/s as altitude drops
            const float target_app_spd = 58.0f + 0.35f * std::clamp(alt_agl, 0.0f, 60.0f);
            const float spd_err = last_airspeed_ - target_app_spd;
            const float spd_rew = std::exp(-0.003f * spd_err * spd_err);

            // Gently encourage flare pitch (4-10 deg) when below 12 m AGL
            const float flare_rew = (alt_agl < 12.0f)
                                        ? 0.8f * std::exp(-20.0f * (pitch_rad - 0.12f) * (pitch_rad - 0.12f))
                                        : 0.0f;
            reward += 2.2f * glide_rew + 1.0f * spd_rew + 1.1f * centerline_rew +
                      1.0f * wings_level_rew + 0.6f * heading_rew + flare_rew;
        } else {
            // Touchdown event!
            if (!touched_down_after_cmd_) {
                touched_down_after_cmd_ = true;
                const bool soft_touch = (vy > -4.5f) && (std::abs(roll_rad) < 0.25f) && (abs_x < kRunwayHalfWidthM);
                if (soft_touch) {
                    const float softness = std::exp(-0.25f * vy * vy);
                    reward += 100.0f + 80.0f * softness;
                } else {
                    reward -= 40.0f;
                }
            }

            // Rollout braking on centerline toward complete stop
            const float brake_rew = 2.4f * std::exp(-0.045f * ground_speed);
            const float decel_bonus = (u_thr_raw < -0.25f) ? 0.8f : -0.4f;
            reward += brake_rew + decel_bonus + 1.2f * centerline_rew + 0.6f * heading_rew;

            if (ground_speed < 1.5f && abs_x < kRunwayHalfWidthM) {
                landed_stopped_ = true;
                flight_phase_ = 5;
                reward += 300.0f;
                // In training, complete the episode cleanly on full stop; in Studio, stay parked peacefully!
                if (auto_landing_trigger_) {
                    terminated = true;
                }
            }
        }
    }

    reward -= ctrl_smooth_pen;

    // Crash / safety termination checks
    const bool hard_impact = on_ground && (vy < -8.5f);
    const bool bad_ground_attitude = on_ground && (std::abs(roll_rad) > 0.65f || pitch_rad < -0.35f || pitch_rad > 0.60f);
    const bool airborne_upside_down = !on_ground && (std::abs(roll_rad) > 1.35f || std::abs(pitch_rad) > 1.05f);
    const bool runway_excursion = on_ground && (abs_x > 55.0f);
    const bool out_of_bounds = (alt_agl > 360.0f) || (abs_x > 250.0f) || (post_pose.pos[2] < -90.0f) || (post_pose.pos[2] > 4320.0f);

    if (hard_impact || bad_ground_attitude || airborne_upside_down || runway_excursion || out_of_bounds) {
        reward -= 120.0f;
        terminated = true;
    }

    const bool truncated = (!terminated) && auto_landing_trigger_ && (step_count_ >= 1800ULL);

    write_observation(post_pose, last_wind_, last_airspeed_, last_aoa_rad_, last_sideslip_rad_, on_ground, obs_out);
    return StepOutcome{reward, terminated, truncated};
}

void HalTejasFlight3DEnv::write_observation(
    const BodyPose& pose,
    const std::array<float, 3>& wind,
    float airspeed,
    float aoa_rad,
    float sideslip_rad,
    bool on_ground,
    std::span<float> obs_out) const {
    const float alt_agl = std::max(0.0f, pose.pos[1] - kCgHeightM);
    const float target_alt = landing_cmd_ ? 0.0f : target_cruise_alt_m_;
    const float target_spd = landing_cmd_
                                 ? (on_ground ? 0.0f : (58.0f + 0.35f * std::clamp(alt_agl, 0.0f, 60.0f)))
                                 : target_cruise_speed_mps_;

    obs_out[0] = pose.pos[0];
    obs_out[1] = alt_agl;
    obs_out[2] = pose.pos[2] * 0.001f; // Downrange in km for well-conditioned neural inputs

    obs_out[3] = pose.quat[0];
    obs_out[4] = pose.quat[1];
    obs_out[5] = pose.quat[2];
    obs_out[6] = pose.quat[3];

    obs_out[7] = pose.lin_vel[0];
    obs_out[8] = pose.lin_vel[1];
    obs_out[9] = pose.lin_vel[2];

    obs_out[10] = pose.ang_vel[0];
    obs_out[11] = pose.ang_vel[1];
    obs_out[12] = pose.ang_vel[2];

    obs_out[13] = wind[0];
    obs_out[14] = wind[1];
    obs_out[15] = wind[2];

    obs_out[16] = airspeed;
    obs_out[17] = aoa_rad;
    obs_out[18] = sideslip_rad;
    obs_out[19] = pose.lin_vel[1];
    obs_out[20] = on_ground ? 1.0f : 0.0f;

    obs_out[21] = landing_cmd_ ? 1.0f : 0.0f;
    obs_out[22] = target_alt;
    obs_out[23] = target_spd;
    obs_out[24] = pose.pos[0]; // Runway centerline lateral error (m)
    obs_out[25] = static_cast<float>(flight_phase_) / 5.0f;
}

void HalTejasFlight3DEnv::capture_snapshot(SceneSnapshot& out) const {
    physics_.collect_snapshot(step_count_, sim_time_, out);
}

} // namespace rt
