#include "rt_infer/world_model_runner.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace rt {

namespace {

// Gram-Schmidt orthonormalization of 6D continuous rotation -> canonical xyzw unit quaternion (w >= 0)
std::array<float, 4> rot6d_to_canonical_quat(const float* r6) {
    auto norm3 = [](float x, float y, float z) {
        return std::sqrt(x * x + y * y + z * z);
    };

    float a1x = r6[0], a1y = r6[1], a1z = r6[2];
    float a2x = r6[3], a2y = r6[4], a2z = r6[5];

    float n1 = std::max(norm3(a1x, a1y, a1z), 1e-6f);
    float b1x = a1x / n1, b1y = a1y / n1, b1z = a1z / n1;

    float dot = b1x * a2x + b1y * a2y + b1z * a2z;
    float u2x = a2x - dot * b1x;
    float u2y = a2y - dot * b1y;
    float u2z = a2z - dot * b1z;
    float n2 = std::max(norm3(u2x, u2y, u2z), 1e-6f);
    float b2x = u2x / n2, b2y = u2y / n2, b2z = u2z / n2;

    // b3 = cross(b1, b2)
    float b3x = b1y * b2z - b1z * b2y;
    float b3y = b1z * b2x - b1x * b2z;
    float b3z = b1x * b2y - b1y * b2x;

    // Matrix columns are b1, b2, b3 -> m[row][col]
    const float m00 = b1x, m01 = b2x, m02 = b3x;
    const float m10 = b1y, m11 = b2y, m12 = b3y;
    const float m20 = b1z, m21 = b2z, m22 = b3z;

    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
    const float tr = m00 + m11 + m22;
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        w = 0.25f * s;
        x = (m21 - m12) / s;
        y = (m02 - m20) / s;
        z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        w = (m21 - m12) / s;
        x = 0.25f * s;
        y = (m01 + m10) / s;
        z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        w = (m02 - m20) / s;
        x = (m01 + m10) / s;
        y = 0.25f * s;
        z = (m12 + m21) / s;
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        w = (m10 - m01) / s;
        x = (m02 + m20) / s;
        y = (m12 + m21) / s;
        z = 0.25f * s;
    }
    const Quat q = Quat{x, y, z, w}.canonicalized();
    return {q.x, q.y, q.z, q.w};
}

} // namespace

struct OnnxWorldModelRunner::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "RealityTransformer"};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::unique_ptr<Ort::Session> session;
    size_t obs_dim = 0;
    size_t act_dim = 0;

    static constexpr const char* kInputNames[2] = {"state", "action"};
    static constexpr const char* kOutputNames[4] = {
        "next_state_mean",
        "next_state_epistemic_std",
        "pred_reward",
        "pred_done_prob"
    };
};

OnnxWorldModelRunner::OnnxWorldModelRunner(const std::string& onnx_model_path, int intra_op_threads)
    : impl_(std::make_unique<Impl>()) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(std::max(1, intra_op_threads));
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#if defined(_WIN32)
    const std::wstring wpath(onnx_model_path.begin(), onnx_model_path.end());
    impl_->session = std::make_unique<Ort::Session>(impl_->env, wpath.c_str(), opts);
#else
    impl_->session = std::make_unique<Ort::Session>(impl_->env, onnx_model_path.c_str(), opts);
#endif

    const auto state_shape = impl_->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto act_shape = impl_->session->GetInputTypeInfo(1).GetTensorTypeAndShapeInfo().GetShape();
    if (state_shape.size() != 2 || act_shape.size() != 2 || state_shape[1] <= 0 || act_shape[1] <= 0) {
        throw std::runtime_error("Unexpected ONNX World Model input tensor rank or shape");
    }
    impl_->obs_dim = static_cast<size_t>(state_shape[1]);
    impl_->act_dim = static_cast<size_t>(act_shape[1]);
}

OnnxWorldModelRunner::~OnnxWorldModelRunner() = default;

size_t OnnxWorldModelRunner::obs_dim() const noexcept {
    return impl_->obs_dim;
}

size_t OnnxWorldModelRunner::act_dim() const noexcept {
    return impl_->act_dim;
}

WorldModelBatchOutput OnnxWorldModelRunner::step_batch(
    std::span<const float> states,
    std::span<const float> actions,
    size_t batch_size) const {
    if (batch_size == 0) {
        throw std::invalid_argument("batch_size must be > 0");
    }
    if (states.size() < batch_size * impl_->obs_dim || actions.size() < batch_size * impl_->act_dim) {
        throw std::invalid_argument("Input buffer smaller than batch_size * dim");
    }

    const std::array<int64_t, 2> s_shape{static_cast<int64_t>(batch_size), static_cast<int64_t>(impl_->obs_dim)};
    const std::array<int64_t, 2> a_shape{static_cast<int64_t>(batch_size), static_cast<int64_t>(impl_->act_dim)};

    // ORT CreateTensor takes non-const T* although it does not mutate input memory
    auto s_tensor = Ort::Value::CreateTensor<float>(
        impl_->mem_info, const_cast<float*>(states.data()), batch_size * impl_->obs_dim,
        s_shape.data(), s_shape.size());
    auto a_tensor = Ort::Value::CreateTensor<float>(
        impl_->mem_info, const_cast<float*>(actions.data()), batch_size * impl_->act_dim,
        a_shape.data(), a_shape.size());

    std::array<Ort::Value, 2> inputs{std::move(s_tensor), std::move(a_tensor)};
    auto outputs = impl_->session->Run(
        Ort::RunOptions{nullptr},
        Impl::kInputNames,
        inputs.data(),
        inputs.size(),
        Impl::kOutputNames,
        4);

    WorldModelBatchOutput out{};
    out.batch_size = batch_size;
    out.obs_dim = impl_->obs_dim;

    const float* mean_ptr = outputs[0].GetTensorData<float>();
    const float* std_ptr = outputs[1].GetTensorData<float>();
    const float* rew_ptr = outputs[2].GetTensorData<float>();
    const float* done_ptr = outputs[3].GetTensorData<float>();

    out.next_state_mean.assign(mean_ptr, mean_ptr + batch_size * impl_->obs_dim);
    out.next_state_epistemic_std.assign(std_ptr, std_ptr + batch_size * impl_->obs_dim);
    out.pred_reward.assign(rew_ptr, rew_ptr + batch_size);
    out.pred_done_prob.assign(done_ptr, done_ptr + batch_size);
    return out;
}

WorldModelStepOutput OnnxWorldModelRunner::step(
    std::span<const float> state,
    std::span<const float> action) const {
    auto batch = step_batch(state, action, 1);
    WorldModelStepOutput out{};
    out.next_state_mean = std::move(batch.next_state_mean);
    out.next_state_epistemic_std = std::move(batch.next_state_epistemic_std);
    out.pred_reward = batch.pred_reward[0];
    out.pred_done_prob = batch.pred_done_prob[0];
    return out;
}

void OnnxWorldModelRunner::decode_rover_ghosts(
    const SceneSnapshot& gt_snapshot,
    const WorldModelStepOutput& pred,
    std::vector<GhostBodyPose>& ghosts_out) {
    ghosts_out.clear();
    if (pred.next_state_mean.size() < 34) {
        return;
    }

    const float mean_epi_std =
        std::accumulate(pred.next_state_epistemic_std.begin(), pred.next_state_epistemic_std.end(), 0.0f) /
        static_cast<float>(std::max<size_t>(1, pred.next_state_epistemic_std.size()));

    for (const auto& body : gt_snapshot.ground_truth) {
        if (body.label == "rover") {
            GhostBodyPose g{};
            g.body_id = body.body_id;
            g.pred_pos = {pred.next_state_mean[0], pred.next_state_mean[1], pred.next_state_mean[2]};
            g.pred_quat = rot6d_to_canonical_quat(&pred.next_state_mean[3]);
            g.epistemic_std = mean_epi_std;
            ghosts_out.push_back(g);
        } else if (body.label == "target_block") {
            GhostBodyPose g{};
            g.body_id = body.body_id;
            g.pred_pos = {pred.next_state_mean[15], pred.next_state_mean[16], pred.next_state_mean[17]};
            g.pred_quat = rot6d_to_canonical_quat(&pred.next_state_mean[18]);
            g.epistemic_std = mean_epi_std;
            ghosts_out.push_back(g);
        }
    }
}

void OnnxWorldModelRunner::decode_tejas_ghost(
    const SceneSnapshot& gt_snapshot,
    const WorldModelStepOutput& pred,
    std::vector<GhostBodyPose>& ghosts_out) {
    ghosts_out.clear();
    if (pred.next_state_mean.size() < 28) {
        return;
    }

    const float mean_epi_std =
        std::accumulate(pred.next_state_epistemic_std.begin(), pred.next_state_epistemic_std.end(), 0.0f) /
        static_cast<float>(std::max<size_t>(1, pred.next_state_epistemic_std.size()));

    constexpr float kCgHeightM = 1.55f;
    for (const auto& body : gt_snapshot.ground_truth) {
        if (body.label == "hal_tejas") {
            GhostBodyPose g{};
            g.body_id = body.body_id;
            g.pred_pos = {
                pred.next_state_mean[0],
                pred.next_state_mean[1] + kCgHeightM,
                pred.next_state_mean[2] * 1000.0f
            };
            g.pred_quat = rot6d_to_canonical_quat(&pred.next_state_mean[3]);
            g.epistemic_std = mean_epi_std;
            ghosts_out.push_back(g);
            break;
        }
    }
}

struct OnnxPolicyRunner::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "RealityTransformerPilot"};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::unique_ptr<Ort::Session> session;
    size_t obs_dim = 0;
    size_t act_dim = 0;

    static constexpr const char* kInputNames[1] = {"state"};
    static constexpr const char* kOutputNames[1] = {"action"};
};

OnnxPolicyRunner::OnnxPolicyRunner(const std::string& onnx_model_path, int intra_op_threads)
    : impl_(std::make_unique<Impl>()) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(std::max(1, intra_op_threads));
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#if defined(_WIN32)
    const std::wstring wpath(onnx_model_path.begin(), onnx_model_path.end());
    impl_->session = std::make_unique<Ort::Session>(impl_->env, wpath.c_str(), opts);
#else
    impl_->session = std::make_unique<Ort::Session>(impl_->env, onnx_model_path.c_str(), opts);
#endif

    const auto state_shape = impl_->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto act_shape = impl_->session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (state_shape.size() != 2 || act_shape.size() != 2 || state_shape[1] <= 0 || act_shape[1] <= 0) {
        throw std::runtime_error("Unexpected ONNX Policy input/output tensor rank or shape");
    }
    impl_->obs_dim = static_cast<size_t>(state_shape[1]);
    impl_->act_dim = static_cast<size_t>(act_shape[1]);
}

OnnxPolicyRunner::~OnnxPolicyRunner() = default;

size_t OnnxPolicyRunner::obs_dim() const noexcept {
    return impl_->obs_dim;
}

size_t OnnxPolicyRunner::act_dim() const noexcept {
    return impl_->act_dim;
}

std::vector<float> OnnxPolicyRunner::act(std::span<const float> state) const {
    if (state.size() < impl_->obs_dim) {
        throw std::invalid_argument("OnnxPolicyRunner::act state buffer smaller than obs_dim");
    }
    const std::array<int64_t, 2> s_shape{1, static_cast<int64_t>(impl_->obs_dim)};
    auto s_tensor = Ort::Value::CreateTensor<float>(
        impl_->mem_info, const_cast<float*>(state.data()), impl_->obs_dim,
        s_shape.data(), s_shape.size());

    std::array<Ort::Value, 1> inputs{std::move(s_tensor)};
    auto outputs = impl_->session->Run(
        Ort::RunOptions{nullptr},
        Impl::kInputNames,
        inputs.data(),
        inputs.size(),
        Impl::kOutputNames,
        1);

    const float* act_ptr = outputs[0].GetTensorData<float>();
    return std::vector<float>(act_ptr, act_ptr + impl_->act_dim);
}

} // namespace rt
