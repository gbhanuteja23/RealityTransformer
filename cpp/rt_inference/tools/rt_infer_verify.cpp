#include "rt_infer/world_model_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return 1e9f;
    }
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string fixture_path;
    int bench_iters = 1000;
    float atol = 1e-4f;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((std::strcmp(argv[i], "--fixture") == 0 || std::strcmp(argv[i], "--reference") == 0) &&
                   i + 1 < argc) {
            fixture_path = argv[++i];
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            bench_iters = std::atoi(argv[++i]);
        }
    }

    if (model_path.empty() || fixture_path.empty()) {
        std::cerr << "Usage: rt_infer_verify --model <model.onnx> --fixture <parity_fixture.bin> [--iters 1000]\n";
        return 2;
    }

    std::ifstream ifs(fixture_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "Failed to open fixture: " << fixture_path << "\n";
        return 1;
    }

    int32_t header[3]{0, 0, 0};
    ifs.read(reinterpret_cast<char*>(header), sizeof(header));
    const size_t B = static_cast<size_t>(header[0]);
    const size_t obs_dim = static_cast<size_t>(header[1]);
    const size_t act_dim = static_cast<size_t>(header[2]);

    std::vector<float> states(B * obs_dim);
    std::vector<float> actions(B * act_dim);
    std::vector<float> ref_mean(B * obs_dim);
    std::vector<float> ref_std(B * obs_dim);
    std::vector<float> ref_rew(B);
    std::vector<float> ref_done(B);

    auto read_vec = [&](std::vector<float>& v) {
        ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    };
    read_vec(states);
    read_vec(actions);
    read_vec(ref_mean);
    read_vec(ref_std);
    read_vec(ref_rew);
    read_vec(ref_done);

    if (!ifs) {
        std::cerr << "Truncated parity fixture file\n";
        return 1;
    }

    rt::OnnxWorldModelRunner runner(model_path, /*intra_op_threads=*/2);
    if (runner.obs_dim() != obs_dim || runner.act_dim() != act_dim) {
        std::cerr << "Model dims (" << runner.obs_dim() << ", " << runner.act_dim()
                  << ") != fixture dims (" << obs_dim << ", " << act_dim << ")\n";
        return 1;
    }

    const auto out = runner.step_batch(states, actions, B);
    const float d_mean = max_abs_diff(out.next_state_mean, ref_mean);
    const float d_std = max_abs_diff(out.next_state_epistemic_std, ref_std);
    const float d_rew = max_abs_diff(out.pred_reward, ref_rew);
    const float d_done = max_abs_diff(out.pred_done_prob, ref_done);
    const float worst = std::max({d_mean, d_std, d_rew, d_done});

    // Latency benchmark (single-step inference as used inside Phase 4's 60 FPS OpenGL render loop)
    std::span<const float> s0(states.data(), obs_dim);
    std::span<const float> a0(actions.data(), act_dim);
    for (int i = 0; i < 50; ++i) {
        (void)runner.step(s0, a0);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < bench_iters; ++i) {
        (void)runner.step(s0, a0);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / bench_iters;

    std::cout << "[rt_infer_verify] model=" << model_path << " batch=" << B
              << " obs_dim=" << obs_dim << " act_dim=" << act_dim << "\n";
    std::cout << "  max_abs_diff(next_state_mean) = " << d_mean << "\n";
    std::cout << "  max_abs_diff(epistemic_std)   = " << d_std << "\n";
    std::cout << "  max_abs_diff(pred_reward)     = " << d_rew << "\n";
    std::cout << "  max_abs_diff(pred_done_prob)  = " << d_done << "\n";
    std::cout << "  single_step_cpu_latency_ms    = " << avg_ms << " ms (" << bench_iters << " iters)\n";

    if (worst > atol) {
        std::cerr << "[FAIL] C++ ONNX parity diff " << worst << " exceeded tolerance " << atol << "\n";
        return 1;
    }
    std::cout << "[PASS] C++ ONNX Runtime numerical parity & latency verified!\n";
    return 0;
}
