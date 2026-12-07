#include "rt_sim/hal_tejas_env.hpp"
#include "rt_sim/vec_env_runner.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <vector>

namespace {

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        return false;
    }
    return true;
}

} // namespace

int main() {
    bool ok = true;

    // 1. Determinism check (two identical runs with same seed must be bit-exact)
    {
        auto cfg = rt::PhysicsRegimeConfig::make_high_fidelity(true);
        rt::HalTejasFlight3DEnv e1(cfg), e2(cfg);
        std::array<float, 26> o1{}, o2{};
        e1.set_command_flag(rt::TejasCommandFlag::MixedApproachSpawns, 0.0f);
        e2.set_command_flag(rt::TejasCommandFlag::MixedApproachSpawns, 0.0f);
        e1.reset(12345ULL, o1);
        e2.reset(12345ULL, o2);

        const std::array<float, 4> act{0.9f, 0.25f, 0.0f, 0.0f};
        for (int s = 0; s < 180; ++s) {
            auto r1 = e1.step(act, o1);
            auto r2 = e2.step(act, o2);
            ok &= check(r1.reward == r2.reward, "Determinism: reward mismatch");
            for (size_t i = 0; i < 26; ++i) {
                ok &= check(o1[i] == o2[i], "Determinism: obs mismatch");
            }
        }
    }

    // 2. Full-throttle takeoff & positive pitch rotation lifts off the runway cleanly
    {
        auto cfg = rt::PhysicsRegimeConfig::make_nominal();
        rt::HalTejasFlight3DEnv env(cfg);
        env.set_command_flag(rt::TejasCommandFlag::AutoLandingTrigger, 0.0f);
        std::array<float, 26> obs{};
        env.reset(42ULL, obs);
        ok &= check(obs[20] > 0.5f, "Starts on ground");
        ok &= check(obs[1] < 0.2f, "Starts near 0m AGL");

        float max_alt = 0.0f;
        float max_airspeed = 0.0f;
        for (int s = 0; s < 540; ++s) {
            // Accelerate straight, rotate gently once airspeed > 55 m/s
            const float pitch = (obs[16] > 55.0f && obs[1] < 40.0f) ? 0.35f : 0.0f;
            const std::array<float, 4> act{1.0f, pitch, 0.0f, 0.0f};
            auto out = env.step(act, obs);
            (void)out;
            max_alt = std::max(max_alt, obs[1]);
            max_airspeed = std::max(max_airspeed, obs[16]);
            for (float v : obs) {
                ok &= check(std::isfinite(v), "Non-finite observation during takeoff");
            }
        }
        std::cout << "[INFO] Takeoff check: max_airspeed=" << max_airspeed
                  << " m/s, max_alt=" << max_alt << " m\n";
        ok &= check(max_airspeed > 60.0f, "Jet accelerates past 60 m/s");
        ok &= check(max_alt > 15.0f, "Jet lifts off and climbs above 15 m AGL");
    }

    // 3. Wind & drag divergence check (headwind/crosswind + high drag visibly alter flight)
    {
        auto calm = rt::PhysicsRegimeConfig::make_nominal();
        auto windy = rt::PhysicsRegimeConfig::make_nominal();
        windy.wind_x = 12.0f;
        windy.wind_z = -10.0f;
        windy.aero_drag_scale = 2.0f;

        rt::HalTejasFlight3DEnv e_calm(calm), e_wind(windy);
        e_calm.set_command_flag(rt::TejasCommandFlag::AutoLandingTrigger, 0.0f);
        e_wind.set_command_flag(rt::TejasCommandFlag::AutoLandingTrigger, 0.0f);
        std::array<float, 26> o_calm{}, o_wind{};
        e_calm.reset(7ULL, o_calm);
        e_wind.reset(7ULL, o_wind);

        const std::array<float, 4> act{1.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < 240; ++s) {
            e_calm.step(act, o_calm);
            e_wind.step(act, o_wind);
        }
        const float dz_m = std::abs(o_calm[2] - o_wind[2]) * 1000.0f;
        std::cout << "[INFO] Wind/drag divergence after 4s roll: dz=" << dz_m
                  << " m, calm_vz=" << o_calm[9] << ", windy_vz=" << o_wind[9] << "\n";
        ok &= check(dz_m > 3.0f, "Headwind + higher air drag measurably slows ground roll");
        ok &= check(o_wind[13] > 10.0f, "Crosswind reflected in observation");
    }

    // 4. Landing command flag & wheel braking check on VecEnvRunner
    {
        rt::VecEnvRunner runner(rt::EnvKind::HalTejasFlight3D, 4, 2, rt::PhysicsRegimeConfig::make_nominal());
        runner.set_command_flag(-1, rt::TejasCommandFlag::AutoLandingTrigger, 0.0f);
        runner.reset(99ULL);

        std::vector<float> accel(4 * 4, 0.0f);
        for (int i = 0; i < 4; ++i) accel[i * 4 + 0] = 1.0f;
        for (int s = 0; s < 120; ++s) runner.step(accel);
        const float v_before_brake = runner.obs_data()[9];

        // Command landing & apply full wheel brakes (throttle = -1.0)
        runner.set_command_flag(-1, rt::TejasCommandFlag::LandingCommand, 1.0f);
        std::vector<float> brake(4 * 4, 0.0f);
        for (int i = 0; i < 4; ++i) brake[i * 4 + 0] = -1.0f;
        for (int s = 0; s < 180; ++s) runner.step(brake);
        const float v_after_brake = runner.obs_data()[9];
        const float cmd_obs = runner.obs_data()[21];
        std::cout << "[INFO] Braking check: v_before=" << v_before_brake
                  << " m/s, v_after=" << v_after_brake << " m/s, landing_cmd_obs=" << cmd_obs << "\n";
        ok &= check(cmd_obs > 0.5f, "Landing command flag propagated into obs[21]");
        ok &= check(v_after_brake < v_before_brake * 0.4f, "Wheel brakes strongly decelerate jet on runway");
    }

    if (!ok) {
        return 1;
    }
    std::cout << "ALL HAL_TEJAS_FLIGHT_3D TESTS PASSED!\n";
    return 0;
}
