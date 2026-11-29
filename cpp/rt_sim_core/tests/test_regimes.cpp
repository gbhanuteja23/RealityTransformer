#include "rt_sim/env.hpp"

#include <cmath>
#include <iostream>
#include <vector>

namespace {

bool check_regime_divergence(rt::EnvKind kind, const char* name) {
    auto nominal = rt::create_environment(kind, rt::PhysicsRegimeConfig::make_nominal());
    auto hifi = rt::create_environment(kind, rt::PhysicsRegimeConfig::make_high_fidelity(/*randomize=*/false));

    const auto spec = nominal->spec();
    std::vector<float> obs_nom(static_cast<size_t>(spec.obs_dim), 0.0f);
    std::vector<float> obs_hifi(static_cast<size_t>(spec.obs_dim), 0.0f);
    std::vector<float> act(static_cast<size_t>(spec.act_dim), 0.65f);

    nominal->reset(777ULL, obs_nom);
    hifi->reset(777ULL, obs_hifi);

    for (int t = 0; t < 45; ++t) {
        if (spec.act_dim >= 2) {
            act[0] = 0.85f;
            act[1] = 0.25f * std::sin(0.1f * static_cast<float>(t));
        } else {
            act[0] = 0.5f * std::sin(0.2f * static_cast<float>(t));
        }
        nominal->step(act, obs_nom);
        hifi->step(act, obs_hifi);
    }

    double l2_diff = 0.0;
    for (size_t i = 0; i < obs_nom.size(); ++i) {
        const double d = static_cast<double>(obs_nom[i]) - static_cast<double>(obs_hifi[i]);
        l2_diff += d * d;
    }
    l2_diff = std::sqrt(l2_diff);

    std::cout << "[INFO] " << name << " Nominal vs HighFidelity 45-step L2 divergence = " << l2_diff << "\n";
    if (l2_diff < 1e-2) {
        std::cerr << "[FAIL] " << name << " insufficient physics divergence between Nominal and HighFidelity\n";
        return false;
    }
    return true;
}

} // namespace

int main() {
    bool ok = true;
    ok &= check_regime_divergence(rt::EnvKind::CartPole3D, "CartPole3D");
    ok &= check_regime_divergence(rt::EnvKind::RoverPusher3D, "RoverPusher3D");
    return ok ? 0 : 1;
}
