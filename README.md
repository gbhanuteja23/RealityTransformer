# RealityTransformer

Decoupled Hybrid **C++20 / Python World Model & Reinforcement Learning** engine designed for high-throughput headless multi-environment physics simulation, probabilistic dynamics World Models, Model Predictive Path Integral (MPPI) planning, Stage 2 high-fidelity residual physics adaptation, and zero-overhead C++ ONNX Runtime inference for OpenGL 4.6 PBR / Path-Traced visualization.

## Architecture

1. **`cpp/rt_sim_core`** — Pure C++20 headless simulation library (**zero OpenGL / GLFW / ImGui dependencies**) powered by **Jolt Physics** behind a pluggable `IPhysicsBackend`, supporting deterministic **Nominal** (Stage 1) and **High-Fidelity + Domain Randomization** (Stage 2) regimes across parallel Ryzen CPU threads.
   - `CartPole3D`: Fast articulated rigid-body benchmark.
   - `RoverPusher3D`: 3D rigid-body rover navigating terrain/ramps and pushing movable blocks toward a goal zone.
2. **`cpp/rt_py`** — `nanobind` zero-copy Python extension (`_rt_core`) exposing contiguous observation/action/reward/done buffers wrapped as a `gymnasium` vectorized environment.
3. **`python/rt_wm`** — PyTorch RL & World Model stack (RTX 5060 CUDA):
   - Soft Actor-Critic (**SAC**) continuous control baseline & diverse trajectory collector.
   - **Probabilistic Dynamics Ensemble** ($K=5$ MLP/GRU) predicting state deltas (using continuous 6D rotation encoding), calibrated uncertainty, rewards, and termination.
   - GPU-batched **MPPI / MPC** planner over imagined rollouts.
   - **Stage 2 Residual Physics Adapter** ($f_{\text{hi-fi}} = f_{\text{base}} + f_{\text{res}}$) adapting a frozen Stage 1 World Model to high-fidelity physics from a compact rollout budget.
4. **`cpp/rt_inference`** — Standalone C++20 **ONNX Runtime** inference runner (`OnnxWorldModelRunner`) producing `SceneSnapshot::world_model_ghosts` for side-by-side **Ground Truth vs. Ghost World Model** rendering in Phase 4's OpenGL 4.6 renderer.

## Canonical Conventions

- **Coordinate System:** Right-Handed, **Y-up**, SI units (`m`, `rad`, `kg`, `s`).
- **Rotations:** Canonical positive-hemisphere quaternions `(x, y, z, w)` with `w >= 0` in `SceneSnapshot`; continuous **6D rotation representation** inside neural World Model inputs/targets.
- **State-Action Schema:** See [docs/schema/state_action_v1.json](docs/schema/state_action_v1.json).

## Quickstart (WSL2 Linux / Cross-Platform CMake)

```bash
# 1. Configure & build C++20 core + tests
cmake --preset linux-wsl-release
cmake --build --preset linux-wsl-release
ctest --preset linux-wsl-release --output-on-failure

# 2. Run throughput benchmark
./build/linux-wsl-release/cpp/rt_sim_core/bench_throughput --envs 32 --steps 5000
```
