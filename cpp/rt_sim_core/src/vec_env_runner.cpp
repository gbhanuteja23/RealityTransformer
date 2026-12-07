#include "rt_sim/vec_env_runner.hpp"
#include "rt_sim/cartpole_env.hpp"
#include "rt_sim/hal_tejas_env.hpp"
#include "rt_sim/rover_pusher_env.hpp"

#include <algorithm>
#include <stdexcept>

namespace rt {

std::unique_ptr<IEnvironment> create_environment(EnvKind kind, const PhysicsRegimeConfig& regime) {
    switch (kind) {
        case EnvKind::CartPole3D:
            return std::make_unique<CartPole3DEnv>(regime);
        case EnvKind::RoverPusher3D:
            return std::make_unique<RoverPusher3DEnv>(regime);
        case EnvKind::HalTejasFlight3D:
            return std::make_unique<HalTejasFlight3DEnv>(regime);
        default:
            throw std::invalid_argument("Unknown EnvKind");
    }
}

namespace {

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

} // namespace

VecEnvRunner::VecEnvRunner(EnvKind kind, int num_envs, int num_threads, const PhysicsRegimeConfig& regime)
    : kind_(kind),
      num_envs_(std::max(1, num_envs)),
      regime_(regime) {
    const int hw_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    if (num_threads <= 0) {
        num_threads_ = std::min({num_envs_, hw_threads, 16});
    } else {
        num_threads_ = std::clamp(num_threads, 1, num_envs_);
    }

    envs_.reserve(static_cast<size_t>(num_envs_));
    for (int i = 0; i < num_envs_; ++i) {
        envs_.push_back(create_environment(kind_, regime_));
    }
    spec_ = envs_[0]->spec();
    env_episode_counters_.assign(static_cast<size_t>(num_envs_), 0);

    obs_buf_.assign(static_cast<size_t>(num_envs_) * static_cast<size_t>(spec_.obs_dim), 0.0f);
    terminal_obs_buf_.assign(static_cast<size_t>(num_envs_) * static_cast<size_t>(spec_.obs_dim), 0.0f);
    reward_buf_.assign(static_cast<size_t>(num_envs_), 0.0f);
    terminated_buf_.assign(static_cast<size_t>(num_envs_), 0);
    truncated_buf_.assign(static_cast<size_t>(num_envs_), 0);

    if (num_threads_ > 1) {
        workers_.reserve(static_cast<size_t>(num_threads_));
        for (int w = 0; w < num_threads_; ++w) {
            workers_.emplace_back(&VecEnvRunner::worker_loop, this, w);
        }
    }
}

VecEnvRunner::~VecEnvRunner() {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
}

void VecEnvRunner::set_physics_regime(const PhysicsRegimeConfig& regime) {
    regime_ = regime;
    for (auto& env : envs_) {
        env->set_physics_regime(regime_);
    }
    spec_ = envs_[0]->spec();
}

void VecEnvRunner::set_command_flag(int env_idx, int flag_id, float value) {
    if (env_idx < 0) {
        for (auto& env : envs_) {
            env->set_command_flag(flag_id, value);
        }
        return;
    }
    if (env_idx >= num_envs_) {
        throw std::out_of_range("VecEnvRunner::set_command_flag env_idx out of range");
    }
    envs_[static_cast<size_t>(env_idx)]->set_command_flag(flag_id, value);
}

void VecEnvRunner::reset(uint64_t base_seed) {
    std::fill(env_episode_counters_.begin(), env_episode_counters_.end(), 0);
    std::fill(reward_buf_.begin(), reward_buf_.end(), 0.0f);
    std::fill(terminated_buf_.begin(), terminated_buf_.end(), 0);
    std::fill(truncated_buf_.begin(), truncated_buf_.end(), 0);
    run_parallel(0, base_seed, nullptr);
}

void VecEnvRunner::step(std::span<const float> actions) {
    const size_t expected = static_cast<size_t>(num_envs_) * static_cast<size_t>(spec_.act_dim);
    if (actions.size() < expected) {
        throw std::invalid_argument("VecEnvRunner::step actions buffer too small");
    }
    run_parallel(1, 0, actions.data());
}

SceneSnapshot VecEnvRunner::capture_snapshot(int env_idx) const {
    if (env_idx < 0 || env_idx >= num_envs_) {
        throw std::out_of_range("VecEnvRunner::capture_snapshot env_idx out of range");
    }
    SceneSnapshot snap{};
    envs_[static_cast<size_t>(env_idx)]->capture_snapshot(snap);
    return snap;
}

void VecEnvRunner::run_parallel(int mode, uint64_t base_seed, const float* actions_ptr) {
    if (num_threads_ <= 1) {
        const size_t obs_dim = static_cast<size_t>(spec_.obs_dim);
        const size_t act_dim = static_cast<size_t>(spec_.act_dim);
        for (int i = 0; i < num_envs_; ++i) {
            auto obs_slice = std::span<float>(obs_buf_.data() + static_cast<size_t>(i) * obs_dim, obs_dim);
            if (mode == 0) {
                const uint64_t s = splitmix64(base_seed + static_cast<uint64_t>(i));
                envs_[static_cast<size_t>(i)]->reset(s, obs_slice);
            } else {
                auto act_slice = std::span<const float>(actions_ptr + static_cast<size_t>(i) * act_dim, act_dim);
                const StepOutcome out = envs_[static_cast<size_t>(i)]->step(act_slice, obs_slice);
                reward_buf_[static_cast<size_t>(i)] = out.reward;
                terminated_buf_[static_cast<size_t>(i)] = out.terminated ? 1u : 0u;
                truncated_buf_[static_cast<size_t>(i)] = out.truncated ? 1u : 0u;
                if (out.terminated || out.truncated) {
                    std::copy(obs_slice.begin(), obs_slice.end(),
                              terminal_obs_buf_.data() + static_cast<size_t>(i) * obs_dim);
                    const uint64_t ep = ++env_episode_counters_[static_cast<size_t>(i)];
                    const uint64_t next_seed = splitmix64(
                        (static_cast<uint64_t>(i) + 1ULL) * 0x1000003ULL + ep * 0x9e3779b9ULL);
                    envs_[static_cast<size_t>(i)]->reset(next_seed, obs_slice);
                }
            }
        }
        return;
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);
        task_mode_ = mode;
        task_base_seed_ = base_seed;
        task_actions_ptr_ = actions_ptr;
        pending_workers_ = num_threads_;
        ++generation_;
    }
    cv_start_.notify_all();

    std::unique_lock<std::mutex> lk(mtx_);
    cv_done_.wait(lk, [this]() { return pending_workers_ == 0; });
}

void VecEnvRunner::worker_loop(int worker_idx) {
    uint64_t local_gen = 0;
    const size_t obs_dim = static_cast<size_t>(spec_.obs_dim);
    const size_t act_dim = static_cast<size_t>(spec_.act_dim);

    const int chunk = (num_envs_ + num_threads_ - 1) / num_threads_;
    const int begin_idx = worker_idx * chunk;
    const int end_idx = std::min(num_envs_, begin_idx + chunk);

    for (;;) {
        int mode = 0;
        uint64_t base_seed = 0;
        const float* actions_ptr = nullptr;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_start_.wait(lk, [&]() { return generation_ != local_gen; });
            if (stop_) {
                return;
            }
            local_gen = generation_;
            mode = task_mode_;
            base_seed = task_base_seed_;
            actions_ptr = task_actions_ptr_;
        }

        for (int i = begin_idx; i < end_idx; ++i) {
            auto obs_slice = std::span<float>(obs_buf_.data() + static_cast<size_t>(i) * obs_dim, obs_dim);
            if (mode == 0) {
                const uint64_t s = splitmix64(base_seed + static_cast<uint64_t>(i));
                envs_[static_cast<size_t>(i)]->reset(s, obs_slice);
            } else {
                auto act_slice = std::span<const float>(actions_ptr + static_cast<size_t>(i) * act_dim, act_dim);
                const StepOutcome out = envs_[static_cast<size_t>(i)]->step(act_slice, obs_slice);
                reward_buf_[static_cast<size_t>(i)] = out.reward;
                terminated_buf_[static_cast<size_t>(i)] = out.terminated ? 1u : 0u;
                truncated_buf_[static_cast<size_t>(i)] = out.truncated ? 1u : 0u;
                if (out.terminated || out.truncated) {
                    std::copy(obs_slice.begin(), obs_slice.end(),
                              terminal_obs_buf_.data() + static_cast<size_t>(i) * obs_dim);
                    const uint64_t ep = ++env_episode_counters_[static_cast<size_t>(i)];
                    const uint64_t next_seed = splitmix64(
                        (static_cast<uint64_t>(i) + 1ULL) * 0x1000003ULL + ep * 0x9e3779b9ULL);
                    envs_[static_cast<size_t>(i)]->reset(next_seed, obs_slice);
                }
            }
        }

        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (--pending_workers_ == 0) {
                cv_done_.notify_one();
            }
        }
    }
}

} // namespace rt
