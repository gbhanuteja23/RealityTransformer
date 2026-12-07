#pragma once

#include "rt_sim/env.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace rt {

// Multi-threaded vectorized environment runner owning contiguous float32/uint8 buffers
// for zero-copy sharing with Python/NumPy/PyTorch via nanobind.
class VecEnvRunner {
public:
    VecEnvRunner(
        EnvKind kind,
        int num_envs,
        int num_threads = 0,
        const PhysicsRegimeConfig& regime = PhysicsRegimeConfig::make_nominal());
    ~VecEnvRunner();

    VecEnvRunner(const VecEnvRunner&) = delete;
    VecEnvRunner& operator=(const VecEnvRunner&) = delete;

    [[nodiscard]] EnvSpec spec() const noexcept { return spec_; }
    [[nodiscard]] int num_envs() const noexcept { return num_envs_; }
    [[nodiscard]] int num_threads() const noexcept { return num_threads_; }

    void set_physics_regime(const PhysicsRegimeConfig& regime);
    [[nodiscard]] const PhysicsRegimeConfig& physics_regime() const noexcept { return regime_; }

    // Set a mission/interactive command flag on a specific env (env_idx < 0 applies to all envs)
    void set_command_flag(int env_idx, int flag_id, float value);

    // Resets all environments with deterministic per-env seeds (base_seed + env_idx).
    void reset(uint64_t base_seed);

    // Steps all environments in parallel using contiguous actions [num_envs * act_dim].
    // Automatically resets done environments (terminal obs is replaced by new episode's initial obs,
    // while terminal obs is preserved in last_terminal_obs_buf() for accurate RL bootstrapping).
    void step(std::span<const float> actions);

    // Contiguous buffer views for zero-copy nanobind exposure
    [[nodiscard]] float* obs_data() noexcept { return obs_buf_.data(); }
    [[nodiscard]] const float* obs_data() const noexcept { return obs_buf_.data(); }
    [[nodiscard]] float* terminal_obs_data() noexcept { return terminal_obs_buf_.data(); }
    [[nodiscard]] float* reward_data() noexcept { return reward_buf_.data(); }
    [[nodiscard]] uint8_t* terminated_data() noexcept { return terminated_buf_.data(); }
    [[nodiscard]] uint8_t* truncated_data() noexcept { return truncated_buf_.data(); }

    [[nodiscard]] SceneSnapshot capture_snapshot(int env_idx) const;

private:
    void run_parallel(int mode, uint64_t base_seed, const float* actions_ptr);
    void worker_loop(int worker_idx);

    EnvKind kind_;
    int num_envs_;
    int num_threads_;
    PhysicsRegimeConfig regime_;
    EnvSpec spec_;

    std::vector<std::unique_ptr<IEnvironment>> envs_;
    std::vector<uint64_t> env_episode_counters_;

    std::vector<float> obs_buf_;
    std::vector<float> terminal_obs_buf_;
    std::vector<float> reward_buf_;
    std::vector<uint8_t> terminated_buf_;
    std::vector<uint8_t> truncated_buf_;

    // Persistent worker pool (zero per-step thread spawn overhead)
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t generation_ = 0;
    int pending_workers_ = 0;
    int task_mode_ = 0; // 0 = reset, 1 = step
    uint64_t task_base_seed_ = 0;
    const float* task_actions_ptr_ = nullptr;
};

} // namespace rt
