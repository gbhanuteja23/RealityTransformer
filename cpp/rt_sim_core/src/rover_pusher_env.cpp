#include "rt_sim/rover_pusher_env.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rt {

namespace {

constexpr float kArenaHalfSize = 6.5f;
constexpr float kRoverMass = 6.0f;
constexpr float kBlockMass = 2.2f;
constexpr float kThrottleForceN = 55.0f;
constexpr float kSteeringTorqueNm = 20.0f;
constexpr float kGoalRadiusM = 0.65f;

Quat quat_from_axis_y(float yaw_rad) {
    const float half = 0.5f * yaw_rad;
    return Quat{0.0f, std::sin(half), 0.0f, std::cos(half)}.canonicalized();
}

Quat quat_from_axis_x(float pitch_rad) {
    const float half = 0.5f * pitch_rad;
    return Quat{std::sin(half), 0.0f, 0.0f, std::cos(half)}.canonicalized();
}

std::array<float, 3> rotate_vec_by_quat(const std::array<float, 4>& q, const std::array<float, 3>& v) {
    const float qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    // t = 2 * cross(q.xyz, v)
    const float tx = 2.0f * (qy * v[2] - qz * v[1]);
    const float ty = 2.0f * (qz * v[0] - qx * v[2]);
    const float tz = 2.0f * (qx * v[1] - qy * v[0]);
    // v' = v + qw * t + cross(q.xyz, t)
    return {
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx)
    };
}

float dist3(const std::array<float, 3>& a, const std::array<float, 3>& b) {
    const float dx = a[0] - b[0];
    const float dy = a[1] - b[1];
    const float dz = a[2] - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

float dist_xz(const std::array<float, 3>& a, const std::array<float, 3>& b) {
    const float dx = a[0] - b[0];
    const float dz = a[2] - b[2];
    return std::sqrt(dx * dx + dz * dz);
}

} // namespace

RoverPusher3DEnv::RoverPusher3DEnv(const PhysicsRegimeConfig& regime) : regime_(regime) {}

EnvSpec RoverPusher3DEnv::spec() const {
    return EnvSpec{
        "rover_pusher3d",
        30,
        2,
        400,
        regime_.dt_sec
    };
}

void RoverPusher3DEnv::set_physics_regime(const PhysicsRegimeConfig& config) {
    regime_ = config;
}

void RoverPusher3DEnv::reset(uint64_t seed, std::span<float> obs_out) {
    rng_.seed(seed);
    step_count_ = 0;
    sim_time_ = 0.0;

    float mass_scale = 1.0f;
    float friction_scale = 1.0f;
    Vec3 com_offset{0.0f, 0.0f, 0.0f};
    if (regime_.enable_domain_randomization) {
        std::uniform_real_distribution<float> m_dist(regime_.mass_scale_min, regime_.mass_scale_max);
        std::uniform_real_distribution<float> f_dist(regime_.friction_scale_min, regime_.friction_scale_max);
        std::uniform_real_distribution<float> c_dist(-regime_.com_offset_max_m, regime_.com_offset_max_m);
        mass_scale = m_dist(rng_);
        friction_scale = f_dist(rng_);
        com_offset = {c_dist(rng_), 0.0f, c_dist(rng_)};
    }

    active_lateral_grip_ = regime_.lateral_grip_coeff * friction_scale;
    active_aero_drag_ = regime_.aero_drag_coeff;
    active_vel_friction_slope_ = regime_.velocity_friction_slope;

    physics_.reset_world(regime_);

    // Static arena floor (slightly tilted in HighFidelity regime)
    BodyDesc floor{};
    floor.shape = PrimitiveType::Box;
    floor.half_extents = {kArenaHalfSize + 1.0f, 0.25f, kArenaHalfSize + 1.0f};
    floor.position = {0.0f, -0.25f, 0.0f};
    floor.rotation = quat_from_axis_x(regime_.terrain_tilt_rad);
    floor.friction = regime_.base_friction * friction_scale;
    floor.restitution = regime_.base_restitution;
    floor.is_static = true;
    floor.label = "arena_floor";
    floor_body_ = physics_.create_body(floor);

    // Gentle 3D low-angle ramp on the side of the arena (adds vertical 3D contact geometry)
    BodyDesc ramp{};
    ramp.shape = PrimitiveType::Box;
    ramp.half_extents = {1.5f, 0.08f, 1.4f};
    ramp.position = {3.2f, 0.14f, 1.0f};
    ramp.rotation = quat_from_axis_x(-0.14f);
    ramp.friction = regime_.base_friction * friction_scale;
    ramp.restitution = regime_.base_restitution;
    ramp.is_static = true;
    ramp.label = "ramp";
    ramp_body_ = physics_.create_body(ramp);

    // Arena perimeter boundary walls
    const float wall_h = 0.5f;
    const float wall_t = 0.2f;
    const std::array<std::pair<Vec3, Vec3>, 4> walls = {{
        {{0.0f, wall_h, kArenaHalfSize}, {kArenaHalfSize, wall_h, wall_t}},
        {{0.0f, wall_h, -kArenaHalfSize}, {kArenaHalfSize, wall_h, wall_t}},
        {{kArenaHalfSize, wall_h, 0.0f}, {wall_t, wall_h, kArenaHalfSize}},
        {{-kArenaHalfSize, wall_h, 0.0f}, {wall_t, wall_h, kArenaHalfSize}},
    }};
    for (size_t i = 0; i < walls.size(); ++i) {
        BodyDesc w{};
        w.shape = PrimitiveType::Box;
        w.position = walls[i].first;
        w.half_extents = walls[i].second;
        w.friction = 0.4f;
        w.restitution = 0.2f;
        w.is_static = true;
        w.label = "wall_" + std::to_string(i);
        physics_.create_body(w);
    }

    // Randomized initial rover, block, and goal positions
    std::uniform_real_distribution<float> rover_x_dist(-1.2f, 1.2f);
    std::uniform_real_distribution<float> rover_z_dist(-2.2f, -1.2f);
    std::uniform_real_distribution<float> yaw_dist(-0.6f, 0.6f);
    std::uniform_real_distribution<float> block_x_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> block_z_dist(-0.2f, 0.8f);
    std::uniform_real_distribution<float> goal_x_dist(-1.6f, 1.6f);
    std::uniform_real_distribution<float> goal_z_dist(2.2f, 3.6f);

    const float rx = rover_x_dist(rng_);
    const float rz = rover_z_dist(rng_);
    const float ryaw = yaw_dist(rng_);
    const float bx = block_x_dist(rng_);
    const float bz = block_z_dist(rng_);
    goal_pos_ = {goal_x_dist(rng_), 0.30f, goal_z_dist(rng_)};

    // Rover chassis
    BodyDesc rover{};
    rover.shape = PrimitiveType::Box;
    rover.half_extents = {0.35f, 0.14f, 0.50f};
    rover.position = {rx, 0.16f, rz};
    rover.rotation = quat_from_axis_y(ryaw);
    rover.com_offset = com_offset;
    rover.mass = kRoverMass * mass_scale;
    rover.friction = std::max(0.15f, regime_.base_friction * 0.45f * friction_scale);
    rover.restitution = regime_.base_restitution;
    rover.linear_damping = regime_.linear_damping;
    rover.angular_damping = regime_.angular_damping + 0.35f;
    rover.label = "rover";
    rover_body_ = physics_.create_body(rover);

    // Movable target rigid block
    BodyDesc block{};
    block.shape = PrimitiveType::Box;
    block.half_extents = {0.30f, 0.30f, 0.30f};
    block.position = {bx, 0.32f, bz};
    block.rotation = quat_from_axis_y(yaw_dist(rng_) * 0.5f);
    block.com_offset = {com_offset.x * 0.5f, 0.0f, com_offset.z * 0.5f};
    block.mass = kBlockMass * mass_scale;
    block.friction = regime_.base_friction * friction_scale;
    block.restitution = regime_.base_restitution;
    block.linear_damping = regime_.linear_damping;
    block.angular_damping = regime_.angular_damping + 0.10f;
    block.label = "target_block";
    block_body_ = physics_.create_body(block);

    // Let bodies settle one tiny step or initialize distances directly
    const BodyPose rover_pose = physics_.get_body_pose(rover_body_);
    const BodyPose block_pose = physics_.get_body_pose(block_body_);
    prev_block_goal_dist_ = dist_xz(block_pose.pos, goal_pos_);
    prev_rover_block_dist_ = dist3(rover_pose.pos, block_pose.pos);

    write_observation(obs_out);
}

StepOutcome RoverPusher3DEnv::step(std::span<const float> action, std::span<float> obs_out) {
    if (action.size() < 2) {
        throw std::invalid_argument("RoverPusher3DEnv::step expects action size >= 2");
    }

    const float throttle = std::clamp(action[0], -1.0f, 1.0f);
    const float steer = std::clamp(action[1], -1.0f, 1.0f);

    const BodyPose rover = physics_.get_body_pose(rover_body_);
    const BodyPose block = physics_.get_body_pose(block_body_);

    const auto local_right = rotate_vec_by_quat(rover.quat, {1.0f, 0.0f, 0.0f});
    const auto local_up = rotate_vec_by_quat(rover.quat, {0.0f, 1.0f, 0.0f});
    const auto local_fwd = rotate_vec_by_quat(rover.quat, {0.0f, 0.0f, 1.0f});

    // Apply drive force only when rover is reasonably upright & near ground
    const bool grounded = (rover.pos[1] < 0.75f) && (local_up[1] > 0.5f);
    if (grounded) {
        const float fwd_speed =
            rover.lin_vel[0] * local_fwd[0] +
            rover.lin_vel[1] * local_fwd[1] +
            rover.lin_vel[2] * local_fwd[2];
        const float lat_speed =
            rover.lin_vel[0] * local_right[0] +
            rover.lin_vel[1] * local_right[1] +
            rover.lin_vel[2] * local_right[2];

        // Stage 2 velocity-dependent tire traction loss
        const float speed = std::sqrt(fwd_speed * fwd_speed + lat_speed * lat_speed);
        const float traction_factor = 1.0f / (1.0f + active_vel_friction_slope_ * speed);

        const float drive_f = throttle * kThrottleForceN * traction_factor;
        // Anisotropic lateral tire friction opposing side-slip
        const float lat_f = -active_lateral_grip_ * lat_speed * traction_factor;
        // Rolling resistance
        const float roll_f = -1.2f * fwd_speed;

        Vec3 total_force{
            local_fwd[0] * (drive_f + roll_f) + local_right[0] * lat_f,
            local_fwd[1] * (drive_f + roll_f) + local_right[1] * lat_f,
            local_fwd[2] * (drive_f + roll_f) + local_right[2] * lat_f
        };

        // Quadratic aerodynamic drag in HighFidelity regime
        if (active_aero_drag_ > 0.0f) {
            const float r_speed = std::sqrt(
                rover.lin_vel[0] * rover.lin_vel[0] +
                rover.lin_vel[1] * rover.lin_vel[1] +
                rover.lin_vel[2] * rover.lin_vel[2]);
            total_force.x -= active_aero_drag_ * r_speed * rover.lin_vel[0];
            total_force.y -= active_aero_drag_ * r_speed * rover.lin_vel[1];
            total_force.z -= active_aero_drag_ * r_speed * rover.lin_vel[2];
        }

        physics_.apply_force(rover_body_, total_force);
        physics_.apply_torque(
            rover_body_,
            {local_up[0] * steer * kSteeringTorqueNm * traction_factor,
             local_up[1] * steer * kSteeringTorqueNm * traction_factor,
             local_up[2] * steer * kSteeringTorqueNm * traction_factor});
    }

    // Apply aerodynamic drag to movable block in HighFidelity regime
    if (active_aero_drag_ > 0.0f) {
        const float b_speed = std::sqrt(
            block.lin_vel[0] * block.lin_vel[0] +
            block.lin_vel[1] * block.lin_vel[1] +
            block.lin_vel[2] * block.lin_vel[2]);
        const float c = active_aero_drag_ * 0.6f;
        physics_.apply_force(
            block_body_,
            {-c * b_speed * block.lin_vel[0],
             -c * b_speed * block.lin_vel[1],
             -c * b_speed * block.lin_vel[2]});
    }

    physics_.step(regime_.dt_sec, regime_.collision_substeps);
    ++step_count_;
    sim_time_ += static_cast<double>(regime_.dt_sec);

    write_observation(obs_out);

    const BodyPose rover_after = physics_.get_body_pose(rover_body_);
    const BodyPose block_after = physics_.get_body_pose(block_body_);
    const auto up_after = rotate_vec_by_quat(rover_after.quat, {0.0f, 1.0f, 0.0f});

    const float block_goal_dist = dist_xz(block_after.pos, goal_pos_);
    const float rover_block_dist = dist3(rover_after.pos, block_after.pos);

    const float progress_block = prev_block_goal_dist_ - block_goal_dist;
    const float progress_approach = prev_rover_block_dist_ - rover_block_dist;
    prev_block_goal_dist_ = block_goal_dist;
    prev_rover_block_dist_ = rover_block_dist;

    const bool goal_reached = (block_goal_dist < kGoalRadiusM);
    const bool flipped = (up_after[1] < 0.1f) || (rover_after.pos[1] < -1.0f) || (block_after.pos[1] < -1.0f);
    const bool terminated = goal_reached || flipped;
    const bool truncated = (!terminated) && (static_cast<int>(step_count_) >= 400);

    float reward =
        4.0f * progress_block +
        0.5f * progress_approach -
        0.02f * block_goal_dist -
        0.005f * (throttle * throttle + steer * steer);
    if (goal_reached) {
        reward += 25.0f;
    } else if (flipped) {
        reward -= 10.0f;
    }

    return StepOutcome{reward, terminated, truncated};
}

void RoverPusher3DEnv::write_observation(std::span<float> obs_out) const {
    if (obs_out.size() < 30) {
        throw std::invalid_argument("RoverPusher3DEnv::write_observation expects obs size >= 30");
    }

    const BodyPose rover = physics_.get_body_pose(rover_body_);
    const BodyPose block = physics_.get_body_pose(block_body_);

    // Rover state [0..12]
    obs_out[0] = rover.pos[0];
    obs_out[1] = rover.pos[1];
    obs_out[2] = rover.pos[2];
    obs_out[3] = rover.quat[0];
    obs_out[4] = rover.quat[1];
    obs_out[5] = rover.quat[2];
    obs_out[6] = rover.quat[3];
    obs_out[7] = rover.lin_vel[0];
    obs_out[8] = rover.lin_vel[1];
    obs_out[9] = rover.lin_vel[2];
    obs_out[10] = rover.ang_vel[0];
    obs_out[11] = rover.ang_vel[1];
    obs_out[12] = rover.ang_vel[2];

    // Block state [13..25]
    obs_out[13] = block.pos[0];
    obs_out[14] = block.pos[1];
    obs_out[15] = block.pos[2];
    obs_out[16] = block.quat[0];
    obs_out[17] = block.quat[1];
    obs_out[18] = block.quat[2];
    obs_out[19] = block.quat[3];
    obs_out[20] = block.lin_vel[0];
    obs_out[21] = block.lin_vel[1];
    obs_out[22] = block.lin_vel[2];
    obs_out[23] = block.ang_vel[0];
    obs_out[24] = block.ang_vel[1];
    obs_out[25] = block.ang_vel[2];

    // Goal & relative distance [26..29]
    obs_out[26] = goal_pos_[0];
    obs_out[27] = goal_pos_[1];
    obs_out[28] = goal_pos_[2];
    obs_out[29] = dist3(rover.pos, block.pos);
}

void RoverPusher3DEnv::capture_snapshot(SceneSnapshot& out) const {
    physics_.collect_snapshot(step_count_, sim_time_, out);
    // Append a lightweight static goal-marker pose for Phase 4 visualization
    BodyPose marker{};
    marker.body_id = 9999;
    marker.shape = PrimitiveType::Cylinder;
    marker.half_extents = {kGoalRadiusM, 0.02f, kGoalRadiusM};
    marker.pos = {goal_pos_[0], 0.02f, goal_pos_[2]};
    marker.quat = {0.0f, 0.0f, 0.0f, 1.0f};
    marker.is_static = 1;
    marker.label = "goal_zone";
    out.ground_truth.push_back(std::move(marker));
}

} // namespace rt
