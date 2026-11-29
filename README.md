# RealityTransformer

Decoupled Hybrid **C++20 / Python World Model, Reinforcement Learning & OpenGL 4.6 Compute Path-Traced Engine** designed for high-throughput headless multi-environment physics simulation, probabilistic dynamics World Models, GPU-batched MPPI planning, Stage 2 high-fidelity residual physics adaptation, and real-time / path-traced C++ ONNX Runtime visualization.

---

## Architecture

```text
1. Headless C++20 Simulation Core (Zero OpenGL / GLFW / ImGui)
   cpp/rt_sim_core: IPhysicsBackend (Jolt v5.2.0), CartPole3D & RoverPusher3D,
                    Nominal + High-Fidelity Regimes, VecEnvRunner (50k+ steps/sec)
         │
         ├──▶ nanobind Zero-Copy Bridge (cpp/rt_py -> _rt_core)
         │         │
         │         ▼
         │    2. Python RL & World Model Training (python/rt_wm, PyTorch CUDA)
         │       - Soft Actor-Critic (SAC) baseline + diverse trajectory collector
         │       - K=5 Probabilistic Dynamics Ensemble (6D rotations, Gaussian NLL + rollout loss)
         │       - GPU-batched MPPI / MPC planner over imagined rollouts
         │       - Stage 2 Residual Physics Adapter (f_hi_fi = f_base_frozen + f_res)
         │       - Opset-17 deterministic ONNX export + parity fixtures
         │         │
         │         ▼ Frozen .onnx weights
         └──▶ 3. C++20 ONNX Runtime & OpenGL 4.6 Studio (cpp/rt_inference + cpp/rt_renderer)
                 - OnnxWorldModelRunner (CPU EP, ~0.19 ms/step, 0 MiB VRAM overhead)
                 - OpenGL 4.6 DSA RHI + SAH BVH Compute Path Tracer + A-Trous Denoiser
                 - Raster PBR Preview, ACES/sRGB DisplayPass, Dear ImGui Docking Studio
                 - Live Ground-Truth vs. Translucent Ghost World-Model overlay & Path-Traced Replay
```

---

## Repository Layout

- `docs/schema/state_action_v1.json` — Canonical Right-Handed Y-up SI-unit (`m`, `rad`, `kg`, `s`) state-action specification.
- `cpp/rt_sim_core/` — Pure C++20 headless simulation library (zero graphics symbols).
- `cpp/rt_py/` — `nanobind` Stable ABI zero-copy Python extension (`_rt_core`).
- `cpp/rt_inference/` — Standalone C++20 ONNX Runtime runner (`OnnxWorldModelRunner`) + `rt_infer_verify` CLI.
- `cpp/rt_renderer/` — OpenGL 4.6 Core DSA RHI, Scene Graph, SAH BVH Compute Path Tracer + A-Trous Denoiser, Raster PBR Preview, ACES DisplayPass, Dear ImGui Docking Editor, and Phase 4 `WorldModelBridge`.
- `python/rt_wm/` — PyTorch SAC, Probabilistic Dynamics Ensemble, MPPI planner, Stage 2 Residual Adapter, ONNX exporter, evaluation benchmarks, and `SceneSnapshot` ghost trajectory exporter.

---

## Prerequisites

- **C++ Toolchain:** CMake `>= 3.22`, Ninja, C++20 compiler (`g++ 11+` / `clang++ 14+` on Linux/WSL2, or MSVC 2022 on Windows).
- **OpenGL 4.6 (Phase 4 Renderer):** OpenGL 4.6 Core driver (native Windows GPU or WSL2 with `xvfb`, X11/GL `-dev`, and Mesa `MESA_GL_VERSION_OVERRIDE=4.6` / WSLg NVIDIA).
- **Python & CUDA (Phases 2–3):** Python `3.10+` with development headers (`Python.h`), PyTorch with CUDA 12.8+ for RTX 50-series Blackwell (`sm_120`), `nanobind`, `gymnasium`, `onnx`, `onnxruntime`, `matplotlib`, `pytest`.

---

## Step-by-Step Build, Train & Verification Guide

### Phase 1: Headless C++20 Simulation Core (`rt_sim_core`)

```bash
cmake --preset linux-wsl-release
cmake --build --preset linux-wsl-release
ctest --preset linux-wsl-release --output-on-failure

# Parallel Ryzen throughput benchmark (32 envs, 16 threads)
./build/linux-wsl-release/cpp/rt_sim_core/bench_throughput --envs 32 --steps 2000 --threads 16

# Verify strict zero-OpenGL boundary
nm build/linux-wsl-release/cpp/rt_sim_core/librt_sim_core.a | grep -iE 'glfw|imgui|glDraw|glGen' || echo "ZERO_GRAPHICS_SYMBOLS_VERIFIED"
```

### Phase 2: Python CUDA Environment & Zero-Copy `nanobind` Bridge (`rt_py`)

```bash
# Option A: Using uv with standalone Python 3.11 (includes Python.h headers, no sudo required)
uv python install 3.11
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  --index-strategy unsafe-best-match \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple \
  torch onnxscript -e ./python

# Build _rt_core C++20 extension directly into python/rt_wm/
cmake -S . -B build/linux-wsl-release \
  -DRT_BUILD_PYTHON=ON \
  -DPython_EXECUTABLE="$(pwd)/.venv/bin/python"
cmake --build build/linux-wsl-release --target _rt_core -j8

# Verify zero-copy buffer pointer identity, 6D rotation math, and Gymnasium wrapper
.venv/bin/pytest python/tests/test_rotation6d.py python/tests/test_gym_bridge.py -v
```

### Phase 3: Stage 1 World Model + MPPI & Stage 2 High-Fidelity Residual Adaptation

```bash
# Fast unit & ONNX parity tests
.venv/bin/pytest python/tests/test_world_model.py python/tests/test_onnx_parity.py -v

# Full end-to-end GPU pipeline (CartPole3D Stage 1 + RoverPusher3D Stage 1 & Stage 2 Hi-Fi + report)
.venv/bin/python -u -m rt_wm.cli.run_v1_pipeline --device cuda --out runs/v1_report

# Or run individual stages:
.venv/bin/python -m rt_wm.cli.collect_and_train_stage1 --env cartpole3d --device cuda --out runs/v1_report
.venv/bin/python -m rt_wm.cli.collect_and_train_stage1 --env rover_pusher3d --device cuda --out runs/v1_report
.venv/bin/python -m rt_wm.cli.adapt_stage2_hifi --env rover_pusher3d --device cuda --out runs/v1_report
.venv/bin/python -m rt_wm.cli.evaluate_all --out runs/v1_report
```

Outputs generated under `runs/v1_report/`:
- `rover_hifi_wm.onnx` & `parity_fixture.bin` — Stage 2 residual-adapted ONNX World Model & binary parity fixture.
- `rover_pusher3d/ghost_trajectory_hifi.json` — Ground-truth + Ghost World-Model `SceneSnapshot` sequence for Phase 4 path-traced replay.
- `summary.md`, `stage1_drift.png`, `stage2_hifi_comparison.png`, `stage2_calibration.png`.

### Phase 4 Prep: Standalone C++20 ONNX Runtime Verification (`rt_inference`)

```bash
cmake -S . -B build/linux-wsl-release -DRT_BUILD_INFERENCE=ON
cmake --build build/linux-wsl-release --target rt_inference rt_infer_verify -j8

./build/linux-wsl-release/cpp/rt_inference/rt_infer_verify \
  --model runs/v1_report/rover_hifi_wm.onnx \
  --fixture runs/v1_report/parity_fixture.bin \
  --iters 1000
```

### Phase 4: OpenGL 4.6 PBR / Compute Path Tracer & ImGui Docking Studio (`rt_renderer`)

```bash
# WSL2 Linux build (or use --preset windows-msvc-release on native Windows)
cmake --preset linux-wsl-renderer
cmake --build --preset linux-wsl-renderer

# Run renderer unit + GL runtime + E2E tests
ctest --test-dir build/linux-wsl-renderer -L "unit" --output-on-failure
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=1 \
  xvfb-run -a -s "-screen 0 1280x720x24" \
  ctest --test-dir build/linux-wsl-renderer -L "gl_runtime|e2e" --output-on-failure

# Interactive studio — Live Jolt High-Fidelity physics + C++ ONNX Ghost World Model overlay:
./build/linux-wsl-renderer/cpp/rt_renderer/RealityTransformer \
  --scene worldmodel_live \
  --onnx runs/v1_report/rover_hifi_wm.onnx \
  --regime hifi \
  --mode raster

# Headless high-SPP Compute Path-Traced showcase from saved ghost_trajectory_hifi.json:
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=1 \
  xvfb-run -a -s "-screen 0 1280x720x24" \
  ./build/linux-wsl-renderer/cpp/rt_renderer/RealityTransformer \
    --headless \
    --scene worldmodel_replay \
    --replay runs/v1_report/rover_pusher3d/ghost_trajectory_hifi.json \
    --mode pathtraced \
    --frames 16 \
    --screenshot runs/v1_report/phase4_pathtraced_ghost.ppm
```

---

## Verified v1.0 Benchmarks (Ryzen 9 8940HX + RTX 5060 Laptop 8 GB)

| Benchmark | Result |
|---|---|
| `CartPole3D` headless throughput (32 envs, 16 threads) | **50,397 env-steps/sec** |
| `RoverPusher3D` headless throughput (32 envs, 16 threads) | **57,136 env-steps/sec** |
| Peak RTX 5060 VRAM during World Model + SAC training | **285.9 MiB** (out of 8,151 MiB) |
| `CartPole3D` Stage 1 control return (SAC vs. World-Model MPPI) | SAC `164.5` vs. **MPPI `234.9`** (+42.8%) |
| `RoverPusher3D` Stage 1 25-step open-loop position drift | **0.00035 m** |
| `RoverPusher3D` Stage 2 Hi-Fi 25-step drift (Zero-Shot → Residual) | `0.6542 m` → **`0.0165 m`** (**-97.5%**) |
| C++ ONNX Runtime vs. PyTorch max abs diff (`rover_hifi_wm.onnx`) | **`6.68e-06`** |
| C++ ONNX Runtime single-step CPU latency (0 MiB VRAM) | **`0.194 ms`** |
