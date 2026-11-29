#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "rt_sim/vec_env_runner.hpp"

#include <cstdint>
#include <stdexcept>

namespace nb = nanobind;

namespace {

using FloatArray2D = nb::ndarray<nb::numpy, float, nb::ndim<2>, nb::c_contig>;
using FloatArray1D = nb::ndarray<nb::numpy, float, nb::ndim<1>, nb::c_contig>;
using Uint8Array1D = nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>, nb::c_contig>;
using ActionInput2D = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

} // namespace

NB_MODULE(_rt_core, m) {
    m.doc() = "RealityTransformer zero-copy C++20/Jolt headless simulation bindings";

    nb::enum_<rt::EnvKind>(m, "EnvKind")
        .value("CartPole3D", rt::EnvKind::CartPole3D)
        .value("RoverPusher3D", rt::EnvKind::RoverPusher3D);

    nb::enum_<rt::PhysicsRegime>(m, "PhysicsRegime")
        .value("Nominal", rt::PhysicsRegime::Nominal)
        .value("HighFidelity", rt::PhysicsRegime::HighFidelity);

    nb::enum_<rt::PrimitiveType>(m, "PrimitiveType")
        .value("Box", rt::PrimitiveType::Box)
        .value("Sphere", rt::PrimitiveType::Sphere)
        .value("Capsule", rt::PrimitiveType::Capsule)
        .value("Cylinder", rt::PrimitiveType::Cylinder)
        .value("Plane", rt::PrimitiveType::Plane);

    nb::class_<rt::PhysicsRegimeConfig>(m, "PhysicsRegimeConfig")
        .def(nb::init<>())
        .def_static("make_nominal", &rt::PhysicsRegimeConfig::make_nominal)
        .def_static("make_high_fidelity", &rt::PhysicsRegimeConfig::make_high_fidelity,
                    nb::arg("randomize") = true)
        .def_rw("regime", &rt::PhysicsRegimeConfig::regime)
        .def_rw("dt_sec", &rt::PhysicsRegimeConfig::dt_sec)
        .def_rw("collision_substeps", &rt::PhysicsRegimeConfig::collision_substeps)
        .def_rw("gravity_y", &rt::PhysicsRegimeConfig::gravity_y)
        .def_rw("base_friction", &rt::PhysicsRegimeConfig::base_friction)
        .def_rw("base_restitution", &rt::PhysicsRegimeConfig::base_restitution)
        .def_rw("linear_damping", &rt::PhysicsRegimeConfig::linear_damping)
        .def_rw("angular_damping", &rt::PhysicsRegimeConfig::angular_damping)
        .def_rw("aero_drag_coeff", &rt::PhysicsRegimeConfig::aero_drag_coeff)
        .def_rw("lateral_grip_coeff", &rt::PhysicsRegimeConfig::lateral_grip_coeff)
        .def_rw("velocity_friction_slope", &rt::PhysicsRegimeConfig::velocity_friction_slope)
        .def_rw("terrain_tilt_rad", &rt::PhysicsRegimeConfig::terrain_tilt_rad)
        .def_rw("enable_domain_randomization", &rt::PhysicsRegimeConfig::enable_domain_randomization)
        .def_rw("mass_scale_min", &rt::PhysicsRegimeConfig::mass_scale_min)
        .def_rw("mass_scale_max", &rt::PhysicsRegimeConfig::mass_scale_max)
        .def_rw("friction_scale_min", &rt::PhysicsRegimeConfig::friction_scale_min)
        .def_rw("friction_scale_max", &rt::PhysicsRegimeConfig::friction_scale_max)
        .def_rw("com_offset_max_m", &rt::PhysicsRegimeConfig::com_offset_max_m);

    nb::class_<rt::EnvSpec>(m, "EnvSpec")
        .def_ro("name", &rt::EnvSpec::name)
        .def_ro("obs_dim", &rt::EnvSpec::obs_dim)
        .def_ro("act_dim", &rt::EnvSpec::act_dim)
        .def_ro("max_steps", &rt::EnvSpec::max_steps)
        .def_ro("dt_sec", &rt::EnvSpec::dt_sec);

    nb::class_<rt::BodyPose>(m, "BodyPose")
        .def_ro("body_id", &rt::BodyPose::body_id)
        .def_ro("shape", &rt::BodyPose::shape)
        .def_ro("half_extents", &rt::BodyPose::half_extents)
        .def_ro("pos", &rt::BodyPose::pos)
        .def_ro("quat", &rt::BodyPose::quat)
        .def_ro("lin_vel", &rt::BodyPose::lin_vel)
        .def_ro("ang_vel", &rt::BodyPose::ang_vel)
        .def_ro("is_static", &rt::BodyPose::is_static)
        .def_ro("label", &rt::BodyPose::label);

    nb::class_<rt::GhostBodyPose>(m, "GhostBodyPose")
        .def(nb::init<>())
        .def_rw("body_id", &rt::GhostBodyPose::body_id)
        .def_rw("pred_pos", &rt::GhostBodyPose::pred_pos)
        .def_rw("pred_quat", &rt::GhostBodyPose::pred_quat)
        .def_rw("epistemic_std", &rt::GhostBodyPose::epistemic_std);

    nb::class_<rt::SceneSnapshot>(m, "SceneSnapshot")
        .def_ro("step_index", &rt::SceneSnapshot::step_index)
        .def_ro("sim_time_sec", &rt::SceneSnapshot::sim_time_sec)
        .def_ro("ground_truth", &rt::SceneSnapshot::ground_truth)
        .def_rw("world_model_ghosts", &rt::SceneSnapshot::world_model_ghosts);

    nb::class_<rt::VecEnvRunner>(m, "VecEnv")
        .def(nb::init<rt::EnvKind, int, int, const rt::PhysicsRegimeConfig&>(),
             nb::arg("kind"),
             nb::arg("num_envs") = 16,
             nb::arg("num_threads") = 0,
             nb::arg("regime") = rt::PhysicsRegimeConfig::make_nominal())
        .def("spec", &rt::VecEnvRunner::spec)
        .def("num_envs", &rt::VecEnvRunner::num_envs)
        .def("num_threads", &rt::VecEnvRunner::num_threads)
        .def("set_physics_regime", &rt::VecEnvRunner::set_physics_regime, nb::arg("regime"))
        .def("physics_regime", &rt::VecEnvRunner::physics_regime, nb::rv_policy::reference_internal)
        .def("reset",
             [](rt::VecEnvRunner& self, uint64_t seed) {
                 nb::gil_scoped_release release;
                 self.reset(seed);
             },
             nb::arg("seed") = 42ULL)
        .def("step",
             [](rt::VecEnvRunner& self, ActionInput2D actions) {
                 const auto sp = self.spec();
                 if (static_cast<int>(actions.shape(0)) != self.num_envs() ||
                     static_cast<int>(actions.shape(1)) != sp.act_dim) {
                     throw std::invalid_argument("Action array shape mismatch: expected (num_envs, act_dim)");
                 }
                 const float* ptr = actions.data();
                 const size_t total = static_cast<size_t>(self.num_envs()) * static_cast<size_t>(sp.act_dim);
                 nb::gil_scoped_release release;
                 self.step(std::span<const float>(ptr, total));
             },
             nb::arg("actions"))
        .def("obs_view",
             [](rt::VecEnvRunner& self) {
                 const size_t shape[2] = {
                     static_cast<size_t>(self.num_envs()),
                     static_cast<size_t>(self.spec().obs_dim)};
                 return FloatArray2D(self.obs_data(), 2, shape, nb::handle());
             },
             nb::rv_policy::reference_internal)
        .def("terminal_obs_view",
             [](rt::VecEnvRunner& self) {
                 const size_t shape[2] = {
                     static_cast<size_t>(self.num_envs()),
                     static_cast<size_t>(self.spec().obs_dim)};
                 return FloatArray2D(self.terminal_obs_data(), 2, shape, nb::handle());
             },
             nb::rv_policy::reference_internal)
        .def("reward_view",
             [](rt::VecEnvRunner& self) {
                 const size_t shape[1] = {static_cast<size_t>(self.num_envs())};
                 return FloatArray1D(self.reward_data(), 1, shape, nb::handle());
             },
             nb::rv_policy::reference_internal)
        .def("terminated_view",
             [](rt::VecEnvRunner& self) {
                 const size_t shape[1] = {static_cast<size_t>(self.num_envs())};
                 return Uint8Array1D(self.terminated_data(), 1, shape, nb::handle());
             },
             nb::rv_policy::reference_internal)
        .def("truncated_view",
             [](rt::VecEnvRunner& self) {
                 const size_t shape[1] = {static_cast<size_t>(self.num_envs())};
                 return Uint8Array1D(self.truncated_data(), 1, shape, nb::handle());
             },
             nb::rv_policy::reference_internal)
        .def("capture_snapshot", &rt::VecEnvRunner::capture_snapshot, nb::arg("env_idx") = 0);
}
