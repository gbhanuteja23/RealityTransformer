#include "rt_sim/vec_env_runner.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

bool check_determinism(rt::EnvKind kind, const char* name) {
    constexpr int kEnvs = 8;
    constexpr int kSteps = 120;
    const auto regime = rt::PhysicsRegimeConfig::make_nominal();

    rt::VecEnvRunner run_a(kind, kEnvs, 4, regime);
    rt::VecEnvRunner run_b(kind, kEnvs, 4, regime);

    const auto spec = run_a.spec();
    run_a.reset(12345ULL);
    run_b.reset(12345ULL);

    const size_t obs_total = static_cast<size_t>(kEnvs) * static_cast<size_t>(spec.obs_dim);
    const size_t act_total = static_cast<size_t>(kEnvs) * static_cast<size_t>(spec.act_dim);
    std::vector<float> actions(act_total, 0.0f);

    for (int step = 0; step < kSteps; ++step) {
        for (size_t i = 0; i < act_total; ++i) {
            actions[i] = std::sin(0.15f * static_cast<float>(step) + 0.37f * static_cast<float>(i));
        }
        run_a.step(actions);
        run_b.step(actions);

        // Verify bit-exact equality across runs
        if (std::memcmp(run_a.obs_data(), run_b.obs_data(), obs_total * sizeof(float)) != 0) {
            std::cerr << "[FAIL] " << name << " obs diverged at step " << step << "\n";
            return false;
        }
        if (std::memcmp(run_a.reward_data(), run_b.reward_data(), static_cast<size_t>(kEnvs) * sizeof(float)) != 0) {
            std::cerr << "[FAIL] " << name << " reward diverged at step " << step << "\n";
            return false;
        }

        // Verify finite values
        for (size_t j = 0; j < obs_total; ++j) {
            if (!std::isfinite(run_a.obs_data()[j])) {
                std::cerr << "[FAIL] " << name << " non-finite obs at step " << step << " idx " << j << "\n";
                return false;
            }
        }
    }

    // Verify SceneSnapshot integrity & canonical w >= 0 quaternions
    const rt::SceneSnapshot snap = run_a.capture_snapshot(0);
    if (snap.ground_truth.empty()) {
        std::cerr << "[FAIL] " << name << " empty SceneSnapshot\n";
        return false;
    }
    for (const auto& body : snap.ground_truth) {
        if (body.quat[3] < -1e-6f) {
            std::cerr << "[FAIL] " << name << " quaternion violates canonical hemisphere w >= 0\n";
            return false;
        }
    }

    std::cout << "[PASS] " << name << " bit-exact determinism (" << kEnvs << " envs x " << kSteps
              << " steps, snapshot bodies=" << snap.ground_truth.size() << ")\n";
    return true;
}

} // namespace

int main() {
    bool ok = true;
    ok &= check_determinism(rt::EnvKind::CartPole3D, "CartPole3D");
    ok &= check_determinism(rt::EnvKind::RoverPusher3D, "RoverPusher3D");
    return ok ? 0 : 1;
}
