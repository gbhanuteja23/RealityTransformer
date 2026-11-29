#include "rt_sim/cartpole_env.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rt {

namespace {

constexpr float kCartTrackLimit = 2.4f;
constexpr float kPoleFailAngleRad = 0.42f; // ~24 degrees for balance task
constexpr float kBaseCartMass = 1.0f;
constexpr float kBasePoleMass = 0.15f;

Quat quat_from_axis_z(float angle_rad) {
    const float half = 0.5f * angle_rad;
    return Quat{0.0f, 0.0f, std::sin(half), std::cos(half)}.canonicalized();
}

// Rotate local +Y vector by quaternion q
std::array<float, 3> rotate_up_by_quat(const std::array<float, 4>& q) {
    const float x = q[0], y = q[1], z = q[2], w = q[3];
    // Second column of rotation matrix from quaternion
    return {
        2.0f * (x * y - w * z),
        1.0f - 2.0f * (x * x + z * z),
        2.0f * (y * z + w * x)
    };
}

} // namespace

CartPole3DEnv::CartPole3DEnv(const PhysicsRegimeConfig& regime) : regime_(regime) {}

EnvSpec CartPole3DEnv::spec() const {
    return EnvSpec{
        "cartpole3d",
        10,
        1,
        500,
        regime_.dt_sec
    };
}

void CartPole3DEnv::set_physics_regime(const PhysicsRegimeConfig& config) {
    regime_ = config;
}

void CartPole3DEnv::reset(uint64_t seed, std::span<float> obs_out) {
    rng_.seed(seed);
    step_count_ = 0;
    sim_time_ = 0.0;

    std::uniform_real_distribution<float> init_pos_dist(-0.08f, 0.08f);
    std::uniform_real_distribution<float> init_ang_dist(-0.08f, 0.08f);
    std::uniform_real_distribution<float> init_vel_dist(-0.05f, 0.05f);

    float mass_scale = 1.0f;
    float com_shift_y = 0.0f;
    if (regime_.enable_domain_randomization) {
        std::uniform_real_distribution<float> m_dist(regime_.mass_scale_min, regime_.mass_scale_max);
        std::uniform_real_distribution<float> c_dist(-regime_.com_offset_max_m, regime_.com_offset_max_m);
        mass_scale = m_dist(rng_);
        com_shift_y = c_dist(rng_);
    }

    physics_.reset_world(regime_);

    // Static reference rail body
    BodyDesc rail{};
    rail.shape = PrimitiveType::Box;
    rail.half_extents = {3.0f, 0.05f, 0.05f};
    rail.position = {0.0f, 0.5f, 0.0f};
    rail.is_static = true;
    rail.enable_collisions = false;
    rail.label = "rail";
    rail_body_ = physics_.create_body(rail);

    const float init_x = init_pos_dist(rng_);
    const float init_theta = init_ang_dist(rng_);
    const float init_vx = init_vel_dist(rng_);
    const float init_omega = init_vel_dist(rng_);

    // Cart constrained to TranslationX only
    BodyDesc cart{};
    cart.shape = PrimitiveType::Box;
    cart.half_extents = {0.20f, 0.10f, 0.12f};
    cart.position = {init_x, 0.5f, 0.0f};
    cart.mass = kBaseCartMass * mass_scale;
    cart.linear_damping = regime_.linear_damping;
    cart.angular_damping = regime_.angular_damping;
    cart.enable_collisions = false;
    cart.allowed_dofs_mask = 0x01; // TranslationX only
    cart.label = "cart";
    cart_body_ = physics_.create_body(cart);

    // Pole hinged around Z at cart pivot (init_x, 0.5, 0.0)
    // Local +Y rotated by theta around Z gives (-sin(theta), cos(theta), 0)
    const float pole_cx = init_x - std::sin(init_theta) * pole_half_length_;
    const float pole_cy = 0.5f + std::cos(init_theta) * pole_half_length_;

    BodyDesc pole{};
    pole.shape = PrimitiveType::Capsule;
    pole.half_extents = {0.035f, pole_half_length_, 0.035f};
    pole.position = {pole_cx, pole_cy, 0.0f};
    pole.rotation = quat_from_axis_z(init_theta);
    pole.com_offset = {0.0f, com_shift_y, 0.0f};
    pole.mass = kBasePoleMass * mass_scale;
    pole.linear_damping = regime_.linear_damping * 0.5f;
    pole.angular_damping = regime_.angular_damping * 0.5f;
    pole.enable_collisions = false;
    // TranslationX | TranslationY | RotationZ
    pole.allowed_dofs_mask = static_cast<uint8_t>((1u << 0) | (1u << 1) | (1u << 5));
    pole.label = "pole";
    pole_body_ = physics_.create_body(pole);

    SliderJointDesc slider{};
    slider.body1 = rail_body_;
    slider.body2 = cart_body_;
    slider.slider_axis = {1.0f, 0.0f, 0.0f};
    slider.limits_min = -kCartTrackLimit - 0.1f;
    slider.limits_max = kCartTrackLimit + 0.1f;
    physics_.add_slider_joint(slider);

    HingeJointDesc hinge{};
    hinge.body1 = cart_body_;
    hinge.body2 = pole_body_;
    hinge.world_point = {init_x, 0.5f, 0.0f};
    hinge.hinge_axis = {0.0f, 0.0f, 1.0f};
    hinge.normal_axis = {0.0f, 1.0f, 0.0f};
    physics_.add_hinge_joint(hinge);

    // Apply small initial velocities
    physics_.set_body_state(cart_body_, {init_x, 0.5f, 0.0f}, Quat{}, {init_vx, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f});
    physics_.set_body_state(
        pole_body_,
        {pole_cx, pole_cy, 0.0f},
        quat_from_axis_z(init_theta),
        {init_vx - init_omega * pole_half_length_ * std::cos(init_theta),
         -init_omega * pole_half_length_ * std::sin(init_theta),
         0.0f},
        {0.0f, 0.0f, init_omega});

    write_observation(obs_out);
}

StepOutcome CartPole3DEnv::step(std::span<const float> action, std::span<float> obs_out) {
    if (action.size() < 1) {
        throw std::invalid_argument("CartPole3DEnv::step expects action size >= 1");
    }

    const float u = std::clamp(action[0], -1.0f, 1.0f);
    const BodyPose cart_before = physics_.get_body_pose(cart_body_);
    const BodyPose pole_before = physics_.get_body_pose(pole_body_);

    float force_x = u * active_force_scale_;
    // Stage 2 quadratic aerodynamic drag & rail friction
    if (regime_.aero_drag_coeff > 0.0f) {
        const float vx = cart_before.lin_vel[0];
        force_x -= regime_.aero_drag_coeff * std::abs(vx) * vx;
        const float pv_x = pole_before.lin_vel[0];
        const float pv_y = pole_before.lin_vel[1];
        const float p_speed = std::sqrt(pv_x * pv_x + pv_y * pv_y);
        physics_.apply_force(
            pole_body_,
            {-regime_.aero_drag_coeff * 0.5f * p_speed * pv_x,
             -regime_.aero_drag_coeff * 0.5f * p_speed * pv_y,
             0.0f});
    }
    if (regime_.terrain_tilt_rad != 0.0f) {
        // Subtle gravity bias along track in HighFidelity regime
        force_x += std::sin(regime_.terrain_tilt_rad) * kBaseCartMass * 9.81f;
    }

    physics_.apply_force(cart_body_, {force_x, 0.0f, 0.0f});
    physics_.step(regime_.dt_sec, regime_.collision_substeps);

    ++step_count_;
    sim_time_ += static_cast<double>(regime_.dt_sec);

    write_observation(obs_out);

    const float cart_x = obs_out[0];
    const float sin_theta = obs_out[5];
    const float cos_theta = obs_out[6];
    const float theta = std::atan2(sin_theta, cos_theta);

    const bool terminated = (std::abs(cart_x) > kCartTrackLimit) || (std::abs(theta) > kPoleFailAngleRad);
    const bool truncated = (!terminated) && (static_cast<int>(step_count_) >= 500);

    // Smooth shaped balance reward in [0, 1] per step
    const float upright = std::max(0.0f, cos_theta);
    const float center_pen = 0.05f * (cart_x * cart_x);
    const float ctrl_pen = 0.01f * (u * u);
    const float reward = terminated ? -1.0f : (upright - center_pen - ctrl_pen);

    return StepOutcome{reward, terminated, truncated};
}

void CartPole3DEnv::write_observation(std::span<float> obs_out) const {
    if (obs_out.size() < 10) {
        throw std::invalid_argument("CartPole3DEnv::write_observation expects obs size >= 10");
    }
    const BodyPose cart = physics_.get_body_pose(cart_body_);
    const BodyPose pole = physics_.get_body_pose(pole_body_);
    const auto up = rotate_up_by_quat(pole.quat);

    // Pole tip relative to cart pivot
    const float tip_rel_x = (pole.pos[0] + up[0] * pole_half_length_) - cart.pos[0];
    const float tip_rel_y = (pole.pos[1] + up[1] * pole_half_length_) - cart.pos[1];
    const float tip_rel_z = (pole.pos[2] + up[2] * pole_half_length_) - cart.pos[2];

    // Angle around +Z from +Y: up = (-sin(theta), cos(theta), 0)
    const float sin_theta = -up[0];
    const float cos_theta = up[1];

    obs_out[0] = cart.pos[0];
    obs_out[1] = cart.lin_vel[0];
    obs_out[2] = tip_rel_x;
    obs_out[3] = tip_rel_y;
    obs_out[4] = tip_rel_z;
    obs_out[5] = sin_theta;
    obs_out[6] = cos_theta;
    obs_out[7] = pole.ang_vel[2];
    obs_out[8] = pole.lin_vel[0];
    obs_out[9] = pole.lin_vel[1];
}

void CartPole3DEnv::capture_snapshot(SceneSnapshot& out) const {
    physics_.collect_snapshot(step_count_, sim_time_, out);
}

} // namespace rt
