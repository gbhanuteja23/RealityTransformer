#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "rt_sim/vec_env_runner.hpp"
#include "rt_usd/frame_transform.hpp"
#include "rt_usd/state_bridge.hpp"
#include "rt_usd/usda_io.hpp"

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
        .value("RoverPusher3D", rt::EnvKind::RoverPusher3D)
        .value("HalTejasFlight3D", rt::EnvKind::HalTejasFlight3D);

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
        .def_rw("air_density", &rt::PhysicsRegimeConfig::air_density)
        .def_rw("aero_drag_scale", &rt::PhysicsRegimeConfig::aero_drag_scale)
        .def_rw("wind_x", &rt::PhysicsRegimeConfig::wind_x)
        .def_rw("wind_y", &rt::PhysicsRegimeConfig::wind_y)
        .def_rw("wind_z", &rt::PhysicsRegimeConfig::wind_z)
        .def_rw("wind_gust_std", &rt::PhysicsRegimeConfig::wind_gust_std)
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
        .def("set_command_flag", &rt::VecEnvRunner::set_command_flag,
             nb::arg("env_idx"), nb::arg("flag_id"), nb::arg("value"))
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

    // -------------------------------------------------------------------------
    // OpenUSD (.usda) Shared Scene Schema & Canonical FrameTransform Bindings
    // -------------------------------------------------------------------------
    nb::enum_<rt::usd::UpAxis>(m, "UpAxis")
        .value("Y", rt::usd::UpAxis::Y)
        .value("Z", rt::usd::UpAxis::Z);

    nb::enum_<rt::usd::UsdPrimType>(m, "UsdPrimType")
        .value("Xform", rt::usd::UsdPrimType::Xform)
        .value("Cube", rt::usd::UsdPrimType::Cube)
        .value("Sphere", rt::usd::UsdPrimType::Sphere)
        .value("Cylinder", rt::usd::UsdPrimType::Cylinder)
        .value("Capsule", rt::usd::UsdPrimType::Capsule)
        .value("Mesh", rt::usd::UsdPrimType::Mesh)
        .value("Material", rt::usd::UsdPrimType::Material)
        .value("Shader", rt::usd::UsdPrimType::Shader)
        .value("Scope", rt::usd::UsdPrimType::Scope)
        .value("PhysicsScene", rt::usd::UsdPrimType::PhysicsScene);

    nb::class_<rt::usd::UsdPhysicsMaterial>(m, "UsdPhysicsMaterial")
        .def(nb::init<>())
        .def_rw("has_physics_material", &rt::usd::UsdPhysicsMaterial::has_physics_material)
        .def_rw("static_friction", &rt::usd::UsdPhysicsMaterial::static_friction)
        .def_rw("dynamic_friction", &rt::usd::UsdPhysicsMaterial::dynamic_friction)
        .def_rw("restitution", &rt::usd::UsdPhysicsMaterial::restitution);

    nb::class_<rt::usd::UsdMaterial>(m, "UsdMaterial")
        .def(nb::init<>())
        .def_rw("path", &rt::usd::UsdMaterial::path)
        .def_rw("name", &rt::usd::UsdMaterial::name)
        .def_rw("diffuse_color", &rt::usd::UsdMaterial::diffuse_color)
        .def_rw("roughness", &rt::usd::UsdMaterial::roughness)
        .def_rw("metallic", &rt::usd::UsdMaterial::metallic)
        .def_rw("ior", &rt::usd::UsdMaterial::ior)
        .def_rw("opacity", &rt::usd::UsdMaterial::opacity)
        .def_rw("emissive_color", &rt::usd::UsdMaterial::emissive_color)
        .def_rw("emissive_intensity", &rt::usd::UsdMaterial::emissive_intensity)
        .def_rw("physics_material", &rt::usd::UsdMaterial::physics_material);

    nb::class_<rt::usd::UsdPhysicsProps>(m, "UsdPhysicsProps")
        .def(nb::init<>())
        .def_rw("has_rigid_body", &rt::usd::UsdPhysicsProps::has_rigid_body)
        .def_rw("is_static", &rt::usd::UsdPhysicsProps::is_static)
        .def_rw("kinematic", &rt::usd::UsdPhysicsProps::kinematic)
        .def_rw("has_collider", &rt::usd::UsdPhysicsProps::has_collider)
        .def_rw("mass", &rt::usd::UsdPhysicsProps::mass)
        .def_rw("physics_material_binding", &rt::usd::UsdPhysicsProps::physics_material_binding);

    nb::class_<rt::usd::UsdPrim>(m, "UsdPrim")
        .def(nb::init<>())
        .def_rw("path", &rt::usd::UsdPrim::path)
        .def_rw("name", &rt::usd::UsdPrim::name)
        .def_rw("parent_path", &rt::usd::UsdPrim::parent_path)
        .def_rw("type", &rt::usd::UsdPrim::type)
        .def_rw("visible", &rt::usd::UsdPrim::visible)
        .def_rw("translate", &rt::usd::UsdPrim::translate)
        .def_rw("orient_xyzw", &rt::usd::UsdPrim::orient_xyzw)
        .def_rw("scale", &rt::usd::UsdPrim::scale)
        .def_rw("size", &rt::usd::UsdPrim::size)
        .def_rw("radius", &rt::usd::UsdPrim::radius)
        .def_rw("height", &rt::usd::UsdPrim::height)
        .def_rw("material_binding", &rt::usd::UsdPrim::material_binding)
        .def_rw("physics", &rt::usd::UsdPrim::physics);

    nb::class_<rt::usd::UsdStage>(m, "UsdStage")
        .def(nb::init<>())
        .def_rw("up_axis", &rt::usd::UsdStage::up_axis)
        .def_rw("meters_per_unit", &rt::usd::UsdStage::meters_per_unit)
        .def_rw("default_prim", &rt::usd::UsdStage::default_prim)
        .def_rw("source_path", &rt::usd::UsdStage::source_path)
        .def_ro("warnings", &rt::usd::UsdStage::warnings)
        .def_ro("prims", &rt::usd::UsdStage::prims)
        .def_ro("materials", &rt::usd::UsdStage::materials)
        .def("add_prim", &rt::usd::UsdStage::AddPrim)
        .def("add_material", &rt::usd::UsdStage::AddMaterial)
        .def("find_prim",
             [](rt::usd::UsdStage& self, const std::string& path) -> rt::usd::UsdPrim* {
                 return self.FindPrim(path);
             },
             nb::rv_policy::reference_internal)
        .def("resolve_physics_material", &rt::usd::UsdStage::ResolvePhysicsMaterial);

    m.def("load_usda", [](const std::string& path) {
        rt::usd::UsdStage stage;
        const auto res = rt::usd::LoadUsdaFile(path, stage);
        if (!res.success) {
            throw std::runtime_error(res.error);
        }
        return stage;
    }, nb::arg("path"));

    m.def("parse_usda", [](const std::string& text) {
        rt::usd::UsdStage stage;
        const auto res = rt::usd::ParseUsdaString(text, stage);
        if (!res.success) {
            throw std::runtime_error(res.error);
        }
        return stage;
    }, nb::arg("text"));

    m.def("save_usda", [](const rt::usd::UsdStage& stage, const std::string& path) {
        const auto res = rt::usd::SaveUsdaFile(stage, path);
        if (!res.success) {
            throw std::runtime_error(res.error);
        }
    }, nb::arg("stage"), nb::arg("path"));

    m.def("serialize_usda", &rt::usd::SerializeUsdaString, nb::arg("stage"));

    nb::class_<rt::usd::FrameTransform>(m, "FrameTransform")
        .def_static("canonicalize_quat_xyzw", &rt::usd::FrameTransform::CanonicalizeQuatXYZW)
        .def_static("quat_wxyz_to_xyzw", &rt::usd::FrameTransform::QuatWXYZToXYZW)
        .def_static("quat_xyzw_to_wxyz", &rt::usd::FrameTransform::QuatXYZWToWXYZ)
        .def_static("pos_z_to_y", &rt::usd::FrameTransform::PosZToY, nb::arg("pos_z"), nb::arg("meters_per_unit") = 1.0f)
        .def_static("pos_y_to_z", &rt::usd::FrameTransform::PosYToZ, nb::arg("pos_y"), nb::arg("meters_per_unit") = 1.0f)
        .def_static("scale_z_to_y", &rt::usd::FrameTransform::ScaleZToY, nb::arg("scale_z"), nb::arg("meters_per_unit") = 1.0f)
        .def_static("scale_y_to_z", &rt::usd::FrameTransform::ScaleYToZ, nb::arg("scale_y"), nb::arg("meters_per_unit") = 1.0f)
        .def_static("quat_z_to_y", &rt::usd::FrameTransform::QuatZToY, nb::arg("quat_z_xyzw"))
        .def_static("quat_y_to_z", &rt::usd::FrameTransform::QuatYToZ, nb::arg("quat_y_xyzw"));

    nb::class_<rt::usd::BridgePrimPose>(m, "BridgePrimPose")
        .def(nb::init<>())
        .def_rw("prim_path", &rt::usd::BridgePrimPose::prim_path)
        .def_rw("pos", &rt::usd::BridgePrimPose::pos)
        .def_rw("quat", &rt::usd::BridgePrimPose::quat)
        .def_rw("scale", &rt::usd::BridgePrimPose::scale)
        .def_rw("visible", &rt::usd::BridgePrimPose::visible);

    nb::class_<rt::usd::BridgeGhostPose>(m, "BridgeGhostPose")
        .def(nb::init<>())
        .def_rw("prim_path", &rt::usd::BridgeGhostPose::prim_path)
        .def_rw("pred_pos", &rt::usd::BridgeGhostPose::pred_pos)
        .def_rw("pred_quat", &rt::usd::BridgeGhostPose::pred_quat)
        .def_rw("epistemic_std", &rt::usd::BridgeGhostPose::epistemic_std);

    nb::class_<rt::usd::StateBridgeFrame>(m, "StateBridgeFrame")
        .def(nb::init<>())
        .def_rw("step_index", &rt::usd::StateBridgeFrame::step_index)
        .def_rw("sim_time_sec", &rt::usd::StateBridgeFrame::sim_time_sec)
        .def_rw("source_up_axis", &rt::usd::StateBridgeFrame::source_up_axis)
        .def_rw("source_quat_wxyz", &rt::usd::StateBridgeFrame::source_quat_wxyz)
        .def_rw("source_name", &rt::usd::StateBridgeFrame::source_name)
        .def_rw("prims", &rt::usd::StateBridgeFrame::prims)
        .def_rw("ghosts", &rt::usd::StateBridgeFrame::ghosts);

    nb::class_<rt::usd::StateBridgeServer>(m, "StateBridgeServer")
        .def(nb::init<>())
        .def("start",
             [](rt::usd::StateBridgeServer& self, const std::string& host, uint16_t port) {
                 std::string err;
                 if (!self.Start(host, port, &err)) {
                     throw std::runtime_error(err);
                 }
             },
             nb::arg("bind_host") = "127.0.0.1",
             nb::arg("port") = rt::usd::kDefaultBridgePort)
        .def("stop", &rt::usd::StateBridgeServer::Stop)
        .def("is_running", &rt::usd::StateBridgeServer::IsRunning)
        .def("packets_received", &rt::usd::StateBridgeServer::GetPacketsReceived)
        .def("poll_latest",
             [](rt::usd::StateBridgeServer& self) -> nb::object {
                 rt::usd::StateBridgeFrame frame;
                 if (self.PollLatest(frame)) {
                     return nb::cast(std::move(frame));
                 }
                 return nb::none();
             });
}
