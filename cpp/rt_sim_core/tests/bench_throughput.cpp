#include "rt_sim/vec_env_runner.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

void run_bench(rt::EnvKind kind, const char* name, int num_envs, int steps, int threads) {
    rt::VecEnvRunner runner(kind, num_envs, threads, rt::PhysicsRegimeConfig::make_nominal());
    const auto spec = runner.spec();
    runner.reset(42ULL);

    std::vector<float> actions(static_cast<size_t>(num_envs) * static_cast<size_t>(spec.act_dim), 0.3f);

    // Warmup
    for (int i = 0; i < 20; ++i) {
        runner.step(actions);
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < steps; ++i) {
        runner.step(actions);
    }
    const auto t1 = std::chrono::steady_clock::now();

    const double elapsed = std::chrono::duration<double>(t1 - t0).count();
    const double total_env_steps = static_cast<double>(num_envs) * static_cast<double>(steps);
    const double sps = total_env_steps / elapsed;

    std::cout << name << " | envs=" << num_envs << " threads=" << runner.num_threads()
              << " steps=" << steps << " | " << elapsed << " s | "
              << static_cast<long long>(sps) << " env-steps/sec\n";
}

} // namespace

int main(int argc, char** argv) {
    int num_envs = 32;
    int steps = 2000;
    int threads = 16;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--envs") == 0 && i + 1 < argc) {
            num_envs = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            steps = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        }
    }

    run_bench(rt::EnvKind::CartPole3D, "CartPole3D", num_envs, steps, threads);
    run_bench(rt::EnvKind::RoverPusher3D, "RoverPusher3D", num_envs, steps, threads);
    return 0;
}
