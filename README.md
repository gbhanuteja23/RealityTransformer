# RealityTransformer

Decoupled Hybrid **C++20 / Python World Model, Reinforcement Learning & OpenGL 4.6 Compute Path-Traced Engine** designed for high-throughput headless multi-environment physics simulation, probabilistic dynamics World Models, GPU-batched MPPI planning, Stage 2 high-fidelity residual physics adaptation, and real-time / path-traced C++ ONNX Runtime visualization.

---

## Viewport & Path Tracer Showcase

### RealityTransformer Studio — Live Jolt High-Fidelity + C++ ONNX Ghost World Model

![RealityTransformer Studio — Live Jolt High-Fidelity + C++ ONNX Ghost World Model](docs/images/realitytransformer_studio_live.jpg)

*Interactive Dear ImGui Docking Studio running **Live Jolt High-Fidelity (`Stage 2`) physics** alongside the **C++20 ONNX Runtime World Model (`0.79 ms` CPU, `58.5 FPS` real-time)**. During the rover–block collision near the steel ramp (`Step 119`, `t = 1.98 s`), the World Model's epistemic ensemble disagreement rises (`Epistemic Std = 0.38`), automatically tinting the holographic Ghost World-Model overlay **magenta** while surfacing live position drift (`Rover Drift`, `Block Drift`), regime/re-anchor controls (`World Model Studio`), real-time PBR material sliders (`Material Editor`), path-tracer & A-Trous denoiser settings (`Render Controls`), and frame telemetry (`Telemetry`).*

### Offline Compute Path-Traced & Live Viewport Renders

| Compute Path-Traced + A-Trous Denoised Ghost World Model (`worldmodel_replay`) | Live Jolt Hi-Fi + C++ ONNX Ghost Overlay (`worldmodel_live`, `0.19 ms` CPU) |
| :---: | :---: |
| ![Compute Path-Traced RoverPusher3D with Cyan World-Model Ghost Overlay](docs/images/phase4_pathtraced_ghost.png) | ![Live Jolt High-Fidelity + C++ ONNX Raster PBR with Uncertainty-Tinted Ghost](docs/images/phase4_live_ghost_raster.png) |

| M3–M5 Cornell Box Compute Path Tracer + A-Trous Denoiser (GGX VNDF + Fresnel Sampling) |
| :---: |
| ![Cornell Box Compute Path Tracer](docs/images/phase4_cornell_pathtraced.png) |

---

## Quickstart: Run Directly (PowerShell or WSL2)

Prebuilt WSL2 binaries, ONNX Runtime shared libraries, and trained example World Models are staged locally under `build/bin/` and `build/bin/examples/` (gitignored; automatically built on demand if missing). Use the one-command launcher **`run.ps1`** (Windows PowerShell) or **`scripts/run.sh`** (WSL2/Linux):

### 1. Launch the Engine Studio (Interactive OpenGL 4.6 + Dear ImGui Docking)

```powershell
# Live Jolt High-Fidelity physics + live C++ ONNX World-Model ghost overlay (0.19 ms/step CPU):
.\run.ps1 studio

# Offline Compute Path-Traced replay scrubbing ghost_trajectory_hifi.json:
.\run.ps1 studio-replay

# Built-in Compute Path Tracer scenes (Cornell Box & PBR Showcase):
.\run.ps1 studio-cornell
.\run.ps1 studio-showcase

# Headless Compute Path-Traced screenshot export -> build\bin\examples\showcase_pathtraced.ppm:
.\run.ps1 render-showcase
```

*(In WSL2 bash, replace `.\run.ps1` with `bash scripts/run.sh` — e.g., `bash scripts/run.sh studio`.)*

### 2. Verify Prebuilt Binaries in `build/bin/`

```powershell
# Runs bench_throughput (32 parallel envs) + rt_infer_verify (C++ ONNX parity & CPU latency)
.\run.ps1 verify
```

### 3. Train Your Own World Model (RTX 5060 CUDA)

```powershell
# Full end-to-end Stage 1 (CartPole3D + RoverPusher3D Nominal) & Stage 2 (RoverPusher3D Hi-Fi Residual):
# Automatically refreshes build\bin\examples\ with the newly trained .onnx models & ghost trajectory!
.\run.ps1 train-worldmodel

# Train a single environment:
.\run.ps1 train-cartpole
.\run.ps1 train-rover

# Optional: enable per-episode domain randomization (mass, friction, CoM offset) in Stage 2:
.\run.ps1 train-rover --randomize
```

### 4. Build Native Windows MSVC `.exe` Binaries (Optional)

```powershell
# Compiles native Windows MSVC binaries into build\bin\win64\ alongside onnxruntime.dll
.\run.ps1 build-windows

# Launch native Windows studio directly:
.\build\bin\win64\RealityTransformer.exe --scene worldmodel_live --onnx build\bin\examples\rover_hifi_wm.onnx --regime hifi --mode raster
```

---

## Architecture

```text
1. Headless C++20 Simulation Core (Zero OpenGL / GLFW / ImGui)
   cpp/rt_sim_core: IPhysicsBackend (Jolt v5.2.0), CartPole3D & RoverPusher3D,
                    Nominal + High-Fidelity Regimes, VecEnvRunner (50k+ steps/sec),
                    SceneSnapshot POD contract
         │
         ├──▶ nanobind Zero-Copy Bridge (cpp/rt_py -> _rt_core)
         │         │
         │         ▼
         │    2. Python RL & World Model Training (python/rt_wm, PyTorch CUDA)
         │       - Soft Actor-Critic (SAC) baseline + diverse trajectory collector
         │       - K=5 Vectorized Probabilistic Dynamics Ensemble (6D rotations, NLL + rollout loss)
         │       - GPU-batched MPPI / MPC planner over imagined rollouts
         │       - Stage 2 Residual Physics Adapter (f_hi_fi = f_base_frozen + f_res)
         │       - Opset-17 deterministic ONNX export + parity fixtures
         │         │
         │         ▼ Frozen .onnx weights
         └──▶ 3. C++20 ONNX Runtime & OpenGL 4.6 Studio (cpp/rt_inference + cpp/rt_renderer)
                 - OnnxWorldModelRunner (CPU EP, ~0.19 ms/step, 0 MiB VRAM overhead)
                 - OpenGL 4.6 DSA RHI + SAH BVH Compute Path Tracer + A-Trous Denoiser
                 - Raster PBR Preview, ACES/sRGB DisplayPass, Dear ImGui Docking Studio
                 - Live Ground-Truth vs. Uncertainty-Tinted Ghost World Model & Path-Traced Replay
```

---

## Key Components & Engineering Highlights

### 1. Headless Simulation Core (`cpp/rt_sim_core` — Zero Graphics Dependencies)
- **Jolt Physics `v5.2.0`** behind a pluggable `IPhysicsBackend` (`CROSS_PLATFORM_DETERMINISTIC=ON`, `JobSystemSingleThreaded` per environment so `VecEnvRunner` scales linearly across Ryzen CPU threads with bit-exact determinism).
- **Dual Physics Regimes:**
  - `Nominal` (Stage 1): 1 collision substep, uniform Coulomb friction, zero aero drag.
  - `HighFidelity` (Stage 2): 4 collision substeps, 12 velocity / 4 position iterations, quadratic aerodynamic drag, velocity-dependent tire traction dropoff, 2° terrain tilt, softer restitution, and optional seeded per-episode domain randomization (mass, friction, center-of-mass offset).
- **2-Task Suite:** `CartPole3D` (10-D state, 1-D force) and `RoverPusher3D` (30-D raw / 34-D 6D-rotation state, 2-D throttle + steering torque, anisotropic lateral tire grip, ramp, walls, movable target block, and goal zone).
- **Canonical Conventions:** Right-Handed Y-up, SI units (`m`, `rad`, `kg`, `s`), positive-hemisphere quaternions (`w >= 0`). Schema in [docs/schema/state_action_v1.json](docs/schema/state_action_v1.json).

### 2. Zero-Copy `nanobind` Bridge & 6D Rotations (`cpp/rt_py`, `python/rt_wm`)
- `_rt_core` (`nanobind` Stable ABI) exposes direct zero-copy NumPy buffer views (`obs_view`, `terminal_obs_view`, `reward_view`, `terminated_view`, `truncated_view`, `capture_snapshot`) wrapped by `RTVectorEnv` (`gymnasium`-compatible).
- Continuous **6D rotation representation** (`rotation6d.py`) eliminates quaternion double-cover ($q \equiv -q$) jumps during multi-step World Model rollouts, with differentiable Gram-Schmidt manifold projection.

### 3. RL, Probabilistic World Model, MPPI & Stage 2 Residual Physics (`python/rt_wm`)
- **Soft Actor-Critic (`sac.py`):** Continuous-control baseline and diverse exploration/medium/expert trajectory generator.
- **Probabilistic Dynamics Ensemble (`dynamics_ensemble.py`):** Vectorized $K=5$ ensemble (`EnsembleLinear` via batched `bmm`) predicting $(\Delta s, \log \sigma^2, r, \text{done})$ trained with Gaussian NLL + multi-step autoregressive rollout consistency curriculum.
- **GPU-Batched MPPI Planner (`mppi.py`):** Evaluates 512 candidate action trajectories across all 5 ensemble members on CUDA, maximizing uncertainty-penalized imagined returns.
- **Stage 2 Residual Physics Adapter (`residual_adapter.py`):** Freezes Stage 1 weights $f_{\text{base}}$ and trains a zero-initialized residual ensemble $f_{\text{res}}$ on a compact High-Fidelity rollout budget ($f_{\text{hi-fi}} = f_{\text{base}}^{\text{frozen}} + f_{\text{res}}$).

### 4. Standalone C++20 ONNX Runtime (`cpp/rt_inference`)
- `OnnxWorldModelRunner` runs on Microsoft ONNX Runtime C++ SDK (`CPUExecutionProvider` — `0.194 ms`/step, `0 MiB` GPU VRAM contention with OpenGL 4.6) and decodes 34-D 6D-rotation predictions directly into canonical `GhostBodyPose` structs.

### 5. OpenGL 4.6 PBR / Compute Path Tracer & ImGui Studio (`cpp/rt_renderer`)
- **M1–M3 (`core`, `rhi`, `scene`, `pathtracer`):** OpenGL 4.6 DSA RHI, OBJ/glTF scene graph, SAH BVH builder, GLSL 4.60 Compute Path Tracer with **GGX VNDF + Fresnel-albedo lobe importance sampling** (dielectric white-furnace energy conserving), NEE + MIS, and edge-stopping **A-Trous Denoiser**.
- **M4 (`RealityTransformerRenderer`):** `RasterPreviewPass` (Cook-Torrance PBR + wireframe + procedural sky), `DisplayPass` (ACES Filmic + sRGB + NaN/Inf sanitization + deferred previous-FBO retirement for safe ImGui resizes), and 5-mode `ViewportRenderer` (`PathTraced`, `RasterPBR`, `AlbedoBuffer`, `NormalBuffer`, `BVHHeatmap`).
- **M5 (`RealityTransformerEditor` + CLI):** Dear ImGui Docking studio (`ViewportPanel`, `ControlsPanel`, `MaterialEditorPanel`, `TelemetryPanel`) and full headless/interactive CLI with strict `--frames` validation and PPM screenshot export.
- **Phase 4 (`RealityTransformerWorldModel`):** `WorldModelBridge` + `WorldModelPanel` rendering Ground-Truth Jolt rigid bodies alongside translucent holographic **Ghost World Model** overlays whose tint shifts smoothly cyan → amber → magenta with `epistemic_std`.

---

## Manual Build & Training Commands (From Scratch)

### Prerequisites
- **C++ Toolchain:** CMake `>= 3.22`, Ninja, C++20 compiler (`g++ 11+` / `clang++ 14+` on Linux/WSL2, or MSVC 2022 on Windows).
- **OpenGL 4.6 (Phase 4 Studio):** OpenGL 4.6 Core driver (native Windows GPU or WSL2 with `xvfb`, X11/GL `-dev`, Mesa `MESA_GL_VERSION_OVERRIDE=4.6`, or WSLg NVIDIA).
- **Python & CUDA (Phases 2–3):** Python `3.10+` with `Python.h` headers, PyTorch CUDA 12.8+ for RTX 50-series Blackwell (`sm_120`), `nanobind`, `gymnasium`, `onnx`, `onnxruntime`, `matplotlib`, `pytest`.

### Phase 1: Headless Simulation Core
```bash
cmake --preset linux-wsl-release
cmake --build --preset linux-wsl-release
ctest --preset linux-wsl-release --output-on-failure
./build/linux-wsl-release/cpp/rt_sim_core/bench_throughput --envs 32 --steps 2000 --threads 16
nm build/linux-wsl-release/cpp/rt_sim_core/librt_sim_core.a | grep -iE 'glfw|imgui|glDraw|glGen' || echo "ZERO_GRAPHICS_SYMBOLS_VERIFIED"
```

### Phase 2: Python CUDA Environment & Zero-Copy `nanobind` Bridge
```bash
uv python install 3.11
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  --index-strategy unsafe-best-match \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple \
  torch onnxscript -e ./python

cmake -S . -B build/linux-wsl-release \
  -DRT_BUILD_PYTHON=ON \
  -DPython_EXECUTABLE="$(pwd)/.venv/bin/python"
cmake --build build/linux-wsl-release --target _rt_core -j8
.venv/bin/pytest python/tests/test_rotation6d.py python/tests/test_gym_bridge.py -v
```

### Phase 3: Training World Models & Stage 2 Residual Adaptation
```bash
# Unit & ONNX parity tests
.venv/bin/pytest python/tests/test_world_model.py python/tests/test_onnx_parity.py -v

# Full single-process GPU pipeline (recommended on WSL2)
.venv/bin/python -u -m rt_wm.cli.run_v1_pipeline --device cuda --out runs/v1_report

# Or run individual stages with custom budgets:
.venv/bin/python -m rt_wm.cli.collect_and_train_stage1 --env cartpole3d --device cuda --sac-steps 45000 --wm-epochs 45 --out runs/v1_report
.venv/bin/python -m rt_wm.cli.collect_and_train_stage1 --env rover_pusher3d --device cuda --sac-steps 80000 --wm-epochs 50 --out runs/v1_report
.venv/bin/python -m rt_wm.cli.adapt_stage2_hifi --env rover_pusher3d --device cuda --hifi-transitions 12000 --epochs 55 --out runs/v1_report
.venv/bin/python -m rt_wm.cli.evaluate_all --out runs/v1_report
```

### Phase 4: C++ ONNX Runtime & OpenGL 4.6 Studio
```bash
cmake --preset linux-wsl-renderer
cmake --build --preset linux-wsl-renderer

# Verify C++ ONNX Runtime parity & CPU latency
./build/linux-wsl-renderer/cpp/rt_inference/rt_infer_verify \
  --model runs/v1_report/rover_hifi_wm.onnx \
  --fixture runs/v1_report/parity_fixture.bin \
  --iters 1000

# Run renderer unit, GL runtime, and M4/M5 E2E contract tests
ctest --test-dir build/linux-wsl-renderer -L "unit" --output-on-failure
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=1 \
  MESA_GL_VERSION_OVERRIDE=4.6 MESA_GLSL_VERSION_OVERRIDE=460 \
  xvfb-run -a -s "-screen 0 1280x720x24" \
  ctest --test-dir build/linux-wsl-renderer -L "gl_runtime|viewport_editor|pairwise_tier3" --output-on-failure
```

---

## Verified Test Suites & Benchmarks (Ryzen 9 8940HX + RTX 5060 Laptop 8 GB)

### Automated Verification Matrix

| Suite | Result |
|---|---|
| `rt_sim_core` CTest (`rt_sim_determinism`, `rt_sim_regimes`) | **2/2 PASSED** |
| Zero OpenGL/GLFW/ImGui symbols in `librt_sim_core.a` | **PASSED** (`0` graphics symbols) |
| Python `pytest` (`test_rotation6d`, `test_gym_bridge`, `test_world_model`, `test_onnx_parity`) | **7/7 PASSED** |
| C++ ONNX Runtime `rt_infer_verify` (`rover_hifi_wm.onnx` & `cartpole3d_nominal_wm.onnx`) | **PASSED** (`6.68e-06` max diff, `0.194 ms` CPU) |
| Renderer M1–M3 Unit Tests (`M1_UnitTests`, `M2_SceneTests`, `M3_PathTracerTests`) | **3/3 PASSED** |
| Renderer M1–M3 GL Runtime (`M1_RHIRuntimeTests`, `M2_SceneGLTests`, `M3_PathTracerGLTests`) | **3/3 PASSED** (`8/8` path-tracer GL tests) |
| Milestone 4 E2E Contract Suite (`F16`–`F18`, `P19`–`P23`) | **34/34 PASSED** |
| Milestone 5 ImGui Editor E2E Suite (`F19`, `P24`, `P25`) + CLI `--frames -5` guard | **11/11 PASSED** |
| Phase 4 Live (`worldmodel_live`) + Replay (`worldmodel_replay`) + Cornell Headless Renders | **3/3 PASSED** (exit code 0, zero GL errors) |

### World Model & Engine Performance Metrics

| Metric | Measured Result |
|---|---|
| Headless Simulation Throughput (32 envs, 16 Ryzen threads) | **50,397** (`CartPole3D`) / **57,136** (`RoverPusher3D`) env-steps/sec |
| Peak RTX 5060 VRAM during World Model + SAC Training | **285.9 MiB** (3.5% of 8,151 MiB budget) |
| `CartPole3D` Stage 1 Return (SAC vs. World-Model MPPI) | SAC `164.5` vs. **MPPI `234.9`** (+42.8%) |
| `CartPole3D` Stage 1 25-Step Open-Loop Position Drift | **0.0009 m** (`0.0022 m` at 40 steps) |
| `RoverPusher3D` Stage 1 25-Step Open-Loop Position Drift | **0.00035 m** (`0.00053 m` at 40 steps) |
| `RoverPusher3D` Stage 2 Hi-Fi 25-Step Drift (Zero-Shot → Residual) | `0.6542 m` → **`0.0165 m`** (**-97.5%**) |
| `RoverPusher3D` Stage 2 Hi-Fi 40-Step Drift (Zero-Shot → Residual) | `3.7314 m` → **`0.0271 m`** (**-99.3%**) |
| C++ ONNX Runtime Parity & CPU Latency (`rover_hifi_wm.onnx`) | **`6.68e-06`** max diff, **`0.194 ms`** / step (`0 MiB` VRAM) |

### World Model Evaluation Plots

| Stage 2 High-Fidelity Residual Drift Reduction (`-97.5%`) | Stage 2 Residual Uncertainty Calibration |
| :---: | :---: |
| ![RoverPusher3D Stage 2 Drift Comparison](docs/images/rover_stage2_hifi_comparison.png) | ![RoverPusher3D Uncertainty Calibration](docs/images/rover_stage2_calibration.png) |

| CartPole3D Stage 1 Multi-Step Rollout Drift |
| :---: |
| ![CartPole3D Stage 1 Drift](docs/images/cartpole_stage1_drift.png) |
