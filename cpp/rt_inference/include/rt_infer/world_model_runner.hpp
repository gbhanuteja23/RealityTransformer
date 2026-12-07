#pragma once

#include "rt_sim/types.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace rt {

struct WorldModelStepOutput {
    std::vector<float> next_state_mean;
    std::vector<float> next_state_epistemic_std;
    float pred_reward = 0.0f;
    float pred_done_prob = 0.0f;
};

struct WorldModelBatchOutput {
    size_t batch_size = 0;
    size_t obs_dim = 0;
    std::vector<float> next_state_mean;          // [B * obs_dim]
    std::vector<float> next_state_epistemic_std; // [B * obs_dim]
    std::vector<float> pred_reward;              // [B]
    std::vector<float> pred_done_prob;           // [B]
};

// Standalone C++20 ONNX Runtime inference wrapper (CPU EP by default so it uses zero VRAM
// alongside OpenGL 4.6 PBR / Compute Path Tracing in Phase 4).
class OnnxWorldModelRunner {
public:
    explicit OnnxWorldModelRunner(const std::string& onnx_model_path, int intra_op_threads = 2);
    ~OnnxWorldModelRunner();

    OnnxWorldModelRunner(const OnnxWorldModelRunner&) = delete;
    OnnxWorldModelRunner& operator=(const OnnxWorldModelRunner&) = delete;

    [[nodiscard]] size_t obs_dim() const noexcept;
    [[nodiscard]] size_t act_dim() const noexcept;

    [[nodiscard]] WorldModelStepOutput step(
        std::span<const float> state,
        std::span<const float> action) const;

    [[nodiscard]] WorldModelBatchOutput step_batch(
        std::span<const float> states,
        std::span<const float> actions,
        size_t batch_size) const;

    // Decode a 34-D continuous 6D-rotation RoverPusher3D prediction into canonical GhostBodyPoses
    // ready for translucent ghost overlay rendering in Phase 4's OpenGL 4.6 renderer.
    static void decode_rover_ghosts(
        const SceneSnapshot& gt_snapshot,
        const WorldModelStepOutput& pred,
        std::vector<GhostBodyPose>& ghosts_out);

    // Decode a 28-D continuous 6D-rotation HalTejasFlight3D prediction into a canonical GhostBodyPose
    // (restoring z = z_km * 1000.0 and y = y_agl + kCgHeightM).
    static void decode_tejas_ghost(
        const SceneSnapshot& gt_snapshot,
        const WorldModelStepOutput& pred,
        std::vector<GhostBodyPose>& ghosts_out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Standalone C++20 ONNX Runtime deterministic RL pilot runner (CPU EP, zero VRAM).
// Expects input tensor "state" [B, obs_dim] and output tensor "action" [B, act_dim].
class OnnxPolicyRunner {
public:
    explicit OnnxPolicyRunner(const std::string& onnx_model_path, int intra_op_threads = 2);
    ~OnnxPolicyRunner();

    OnnxPolicyRunner(const OnnxPolicyRunner&) = delete;
    OnnxPolicyRunner& operator=(const OnnxPolicyRunner&) = delete;

    [[nodiscard]] size_t obs_dim() const noexcept;
    [[nodiscard]] size_t act_dim() const noexcept;

    [[nodiscard]] std::vector<float> act(std::span<const float> state) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rt
