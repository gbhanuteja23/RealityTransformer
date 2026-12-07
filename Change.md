# Changelog

All notable changes to **RealityTransformer** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and uses semantic versioning.

---

## [1.0.2] — 2026-12-07

### Added
- **HAL Tejas 6-DOF Fighter Jet Takeoff & On-Demand Landing Environment (`cpp/rt_sim_core`):**
  - Added `HalTejasFlight3DEnv` (`EnvKind::HalTejasFlight3D`, zero OpenGL/GLFW/ImGui symbols) modeling real HAL Tejas Mk1A physical constants (`8,500 kg`, `38.4 m²` delta wing, `8.2 m` span, `84 kN` thrust, tricycle landing-gear wheelbase collider) with angle-of-attack lift/stall polar, ground effect, parasitic/induced/speedbrake drag, 3-axis aerodynamic stability & control surfaces, rolling friction, lateral tire grip, hydraulic wheel brakes, gravity, and 3D wind + Stage 2 Dryden-style turbulence gusts.
  - Added live `IPhysicsBackend::set_gravity()`, atmospheric `PhysicsRegimeConfig` fields (`air_density`, `aero_drag_scale`, `wind_x/y/z`, `wind_gust_std`), and `VecEnvRunner::set_command_flag()` supporting unified `landing_cmd` (`AutoLandingTrigger` in RL training vs. interactive `"COMMAND LANDING (L)"` in Studio).
  - Documented 26-D raw / 28-D 6D-rotation observation & 4-D action layout in [docs/schema/state_action_v1.json](docs/schema/state_action_v1.json) and added `test_hal_tejas` CTest + `python/tests/test_hal_tejas.py`.
- **CUDA Neural Pilot & Stage 1/2 World Model Pipeline (`python/rt_wm`, `cpp/rt_inference`):**
  - Added `export_sac_pilot_onnx` (`python/rt_wm/models/onnx_export.py`), `OnnxPolicyRunner` + `OnnxWorldModelRunner::decode_tejas_ghost` (`cpp/rt_inference`), and `python/rt_wm/cli/train_hal_tejas.py` (with `--resume`).
  - Trained & auto-staged `hal_tejas_pilot.onnx` (`NormalizedSquashedActor`, `8.34e-07` parity, 100% takeoff & touchdown in Nominal and Hi-Fi), `hal_tejas_nominal_wm.onnx` (`0.049 m` 25-step drift), and `hal_tejas_hifi_wm.onnx` (`-94.8%` 25-step Hi-Fi drift reduction, `0.169 ms/step` C++ CPU latency).
- **CC0 PBR Airbase, OpenUSD Stage & Interactive Studio Flight Controls (`cpp/rt_renderer`):**
  - Added `scripts/fetch_airbase_assets.py` (Poly Haven CC0 asphalt/concrete/grass textures + procedural ICAO runway markings & threshold piano keys + `ATTRIBUTION.md`) and `cpp/rt_renderer/assets/stages/hal_tejas_airbase.usda`, auto-staged via `StageStudioOutput.cmake`.
  - Extended `WorldModelBridge` & `WorldModelPanel` with 1:1 HAL Tejas glTF + GPU PBR textures, exact node-hierarchy shared-mesh holographic Ghost Tejas, dynamic red/white PAPI approach lights, ATC tower with rotating radar, live wind-reactive windsock, **"COMMAND LANDING (L)"** button + Go-Around toggle, live Wind/Drag/Friction/Gravity sliders, Manual Override, `Chase / Runway Tower / Wingtip / Free Fly` cameras, `Stage → Built-in Sample Stages` entries, and `.\run.ps1 studio-tejas` / `.\run.ps1 train-tejas`.
- **Technical DevBlog:** Added [docs/DEVBLOG_HAL_TEJAS_FLIGHT_SIM_WORLD_MODEL.md](docs/DEVBLOG_HAL_TEJAS_FLIGHT_SIM_WORLD_MODEL.md) with architecture & sequence diagrams, ONNX training/inference breakdowns, and full-mission Studio screenshots.

---

## [1.0.1] — 2026-12-06

### Added
- **Zero-Dependency Native C++20 OpenUSD Library (`cpp/rt_usd/`, `rt::usd`):**
  - Strictly decoupled from OpenGL/GLFW/ImGui (`0` graphics symbols verified via `nm`).
  - Canonical `FrameTransform` (`frame_transform.hpp/.cpp`): Right-Handed Z-up ↔ Y-up basis rotation ($R_x(-90^\circ)$), positive-magnitude scale/half-extent permutation `(sx, sy, sz) → (sx, sz, sy)`, orientation similarity transform via quaternion conjugation ($q_Y = q_{Z\to Y} q_Z \overline{q_{Z\to Y}}$), `metersPerUnit` scaling, and row-vector USD `matrix4d` TRS composition/decomposition.
  - Spec-compliant `#usda 1.0` ASCII parser and writer (`usda_io.hpp/.cpp`) authoring `MaterialBindingAPI`, `PhysicsMaterialAPI` (`physics:staticFriction`, `physics:dynamicFriction`, `physics:restitution`) on `Material` prims bound via `rel material:binding:physics`, `UsdPreviewSurface` (`info:id`, `outputs:surface.connect`), dynamic `xformOpOrder` (including `matrix4d xformOp:transform`), and `Mesh` normal interpolation (`faceVarying`, `vertex`, `uniform`, `constant`).
  - Explicit flattened-stage diagnostics: warns on unsupported composition arcs (`references`, `payload`, `subLayers`, `variantSets`, `over`), cleanly rejects binary `PXR-USDC` files, and includes optional `scripts/flatten_usd_stage.py` (`pxr`) helper.
- **Hardened C++/Python State Bridge (`cpp/rt_usd/`, `cpp/rt_py/`, `python/rt_wm/usd/`):**
  - Non-blocking cross-platform POSIX/Winsock2 UDP `StateBridgeServer` & `StateBridgeClient` (`--bridge-host` defaulting to `127.0.0.1` with `0.0.0.0` support for WSL2 ↔ Windows networking, `--bridge-port` defaulting to `5555`, and strict `65,000`-byte datagram size guard).
  - Exposed `UsdStage`, `load_usda`, `save_usda`, `FrameTransform`, and `StateBridgeServer` in `_rt_core` (`nanobind`).
  - Added zero-dependency Python `StateBridgeClient` plus `build_mujoco_prim_states` / `build_isaac_prim_states` adapters (`python/rt_wm/usd/state_bridge.py`) and live 60 Hz demo (`scripts/demo_python_state_bridge.py`).
- **Studio Stage Management, Toolbar Menu & Built-in File Browser (`cpp/rt_renderer/`):**
  - `StageManager` unifying Viewport scenes with a live OpenUSD `UsdStage`, `.usda` import/export, and live UDP pose + holographic Ghost streaming.
  - Dockable `Stage` panel (tabbed alongside `Material Editor`) featuring `/World/...` hierarchy, visibility toggles, inline Transform / `UsdPhysics` / `PhysicsMaterialAPI` / Material jump inspector, and explicit **"Driven by Jolt Simulation / Python State Bridge"** Transform slider gating.
  - Cross-platform Dear ImGui `.usda` File Browser modal (`StageFileDialog`), dedicated **`Stage`** top-bar menu, and `--stage <path.usda>` CLI flag.
  - Shipped built-in sample stages (`cpp/rt_renderer/assets/stages/rover_arena.usda` Y-up and `zup_robotics_test.usda` Z-up) plus `.\run.ps1 studio-stage` and `.\run.ps1 demo-bridge`.
- **Studio Branding, Persistent Layout & HiDPI Polish:**
  - Custom **RealityTransformer** isometric-cube / holographic-ghost emblem (`256/64/32 px` transparent PNGs + multi-size Windows `.ico` + `resources/app_icon.rc`), applied via `glfwSetWindowIcon` and featured in a highlighted obsidian **`RealityTransformer STUDIO`** top header bar with cyan → indigo → magenta accent rule.
  - Persistent `ImGui::DockBuilder` layout + `Roboto-Medium.ttf` scalable UI font (`22 px` default, live **Layout → Font Size** menu) saved in `studio_layout.ini` via native `[RealityTransformer][Settings]` `ImGuiSettingsHandler`.
  - Automatic cross-platform CMake `POST_BUILD` staging (`StageStudioOutput.cmake`) updating `build/bin/` (and `build/bin/win64/` on Windows) with rebuilt binaries, fonts, icons, and `.usda` stages while preserving user `studio_layout.ini` tweaks across builds.
- **Testing & Documentation:**
  - Added `RT_UsdCoreTests` (asymmetric off-axis Z-up ↔ Y-up test, OpenUSD schema round-trip, UDP loopback & >65 KB guard) and `python/tests/test_usd_stage_bridge.py` (including optional official Pixar `pxr` schema compliance test).
  - Added [docs/OPENUSD_STAGE_AND_BRIDGE.md](docs/OPENUSD_STAGE_AND_BRIDGE.md), [docs/STUDIO_UI_GUIDE.md](docs/STUDIO_UI_GUIDE.md), and `Change.md`.

### Fixed
- **WSLg Phantom `1280×720` Shadow Box:** Forced interactive WSLg Studio launches in `scripts/run.sh` onto XWayland/X11 (`env -u WAYLAND_DISPLAY`) while preserving NVIDIA D3D12 hardware acceleration, eliminating Weston's stale `libdecor-cairo` drop shadow on maximize.
- **WSLg Missing Cursor & Viewport Focus Capture:** Enabled Dear ImGui GPU-rendered software cursor (`io.MouseDrawCursor = true`) by default inside WSL2 (where Linux Xcursor themes are missing) and synced `Input::SetViewportHovered` / `SetViewportFocused` every frame.
- **WSLg Violent Camera Spin on RMB Drag:** Bypassed XWayland's broken `GLFW_CURSOR_DISABLED` pointer-warp & `XI_RawMotion` coordinates in WSLg, tuned default camera look sensitivity to `0.06` deg/px, and added a per-frame delta safety clamp (`[-120, 120]` px).
- **UI Label Clipping & Header Alignment:** Replaced fixed slider label widths with dynamic `ImGui::CalcTextSize` spacing across `WorldModelPanel`, `ControlsPanel`, and `MaterialEditorPanel`; removed duplicate OS window title text and aligned `File` / `Stage` / `Layout` cleanly to `MenuBarRect()`.

---

## [1.0.0] — 2026-11-29

### Added
- **Phase 0 — Project Foundation:** Root `CMakeLists.txt`, `CMakePresets.json` (`linux-wsl-release`, `linux-wsl-renderer`, `windows-msvc-release`), canonical state/action schema (`docs/schema/state_action_v1.json`), and architectural blueprint.
- **Phase 1 — Headless C++20 Simulation Core (`cpp/rt_sim_core`):**
  - Pluggable `IPhysicsBackend` backed by Jolt Physics `v5.2.0` (`CROSS_PLATFORM_DETERMINISTIC=ON`, zero OpenGL/GLFW/ImGui symbols).
  - `Nominal` (Stage 1) and `HighFidelity` (Stage 2, with 4 substeps, quadratic aero drag, tire traction dropoff, 2° slope, and optional domain randomization) physics regimes.
  - `CartPole3D` and `RoverPusher3D` environments plus multi-threaded `VecEnvRunner` (`50,397` / `57,136` env-steps/sec across 16 Ryzen threads) and POD `SceneSnapshot` contract.
- **Phase 2 — Zero-Copy `nanobind` Bridge (`cpp/rt_py`, `python/rt_wm`):**
  - Stable-ABI `_rt_core` extension exposing zero-copy NumPy views wrapped in `RTVectorEnv` (`gymnasium`-compatible) and continuous 6D rotation manifold utilities (`rotation6d.py`).
- **Phase 3 — RL, Probabilistic World Model, MPPI & Stage 2 Residual Physics (`python/rt_wm`):**
  - Soft Actor-Critic (`sac.py`), vectorized $K=5$ Probabilistic Dynamics Ensemble (`dynamics_ensemble.py`), GPU-batched MPPI planner (`mppi.py`, `+42.8%` over SAC on `CartPole3D`), and Stage 2 Residual Physics Adapter (`residual_adapter.py`, cutting 25-step Hi-Fi drift `-97.5%` from `0.6542 m` → `0.0165 m` and 40-step drift `-99.3%` in `285.9 MiB` peak RTX 5060 VRAM).
  - Deterministic Opset-17 ONNX export and numerical parity fixtures.
- **Phase 4 — Standalone C++20 ONNX Runtime & OpenGL 4.6 Compute Path-Traced Studio (`cpp/rt_inference`, `cpp/rt_renderer`):**
  - `OnnxWorldModelRunner` (`0.194 ms`/step CPU, `6.68e-06` max parity diff, `0 MiB` VRAM contention).
  - OpenGL 4.6 DSA RHI, SAH BVH Compute Path Tracer with GGX VNDF + Fresnel-albedo lobe importance sampling, NEE + MIS, A-Trous Wavelet Denoiser, `RasterPreviewPass`, ACES/sRGB `DisplayPass`, Dear ImGui Docking Studio (`M1`–`M5`), and `WorldModelBridge` / `WorldModelPanel` rendering uncertainty-tinted (`cyan → amber → magenta`) Ghost World Model overlays.
  - One-command launchers (`run.ps1`, `scripts/run.sh`) and [Future_Roadmap.md](Future_Roadmap.md).
