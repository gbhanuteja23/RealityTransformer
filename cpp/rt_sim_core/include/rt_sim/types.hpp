#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace rt {

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Quat {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;

    // Enforce canonical unit quaternion in positive w hemisphere (w >= 0)
    [[nodiscard]] Quat canonicalized() const noexcept {
        const float norm = std::sqrt(x * x + y * y + z * z + w * w);
        if (norm < 1e-8f) {
            return Quat{0.0f, 0.0f, 0.0f, 1.0f};
        }
        const float inv = 1.0f / norm;
        const float sign = (w < 0.0f) ? -1.0f : 1.0f;
        return Quat{x * inv * sign, y * inv * sign, z * inv * sign, w * inv * sign};
    }
};

enum class PrimitiveType : uint8_t {
    Box = 0,
    Sphere = 1,
    Capsule = 2,
    Cylinder = 3,
    Plane = 4
};

struct BodyPose {
    uint32_t body_id = 0;
    PrimitiveType shape = PrimitiveType::Box;
    std::array<float, 3> half_extents{0.5f, 0.5f, 0.5f}; // SI meters
    std::array<float, 3> pos{0.0f, 0.0f, 0.0f};          // RH Y-up, meters
    std::array<float, 4> quat{0.0f, 0.0f, 0.0f, 1.0f};   // (x,y,z,w), w >= 0
    std::array<float, 3> lin_vel{0.0f, 0.0f, 0.0f};      // m/s
    std::array<float, 3> ang_vel{0.0f, 0.0f, 0.0f};      // rad/s
    uint8_t is_static = 0;
    std::string label{};
};

struct GhostBodyPose {
    uint32_t body_id = 0;
    std::array<float, 3> pred_pos{0.0f, 0.0f, 0.0f};
    std::array<float, 4> pred_quat{0.0f, 0.0f, 0.0f, 1.0f};
    float epistemic_std = 0.0f; // Ensemble disagreement for visualization heat tint
};

struct SceneSnapshot {
    uint64_t step_index = 0;
    double sim_time_sec = 0.0;
    std::vector<BodyPose> ground_truth;
    std::vector<GhostBodyPose> world_model_ghosts;
};

} // namespace rt
