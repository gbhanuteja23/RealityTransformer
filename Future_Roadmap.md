# RealityTransformer — Future Roadmap (v1.1 → v3.0)

This roadmap outlines the evolution of **RealityTransformer** from its verified **v1.0 Decoupled Hybrid** foundation (`rt_sim_core` + Jolt `v5.2.0` + `nanobind` + PyTorch Probabilistic World Model / MPPI / Stage 2 Residual Physics + C++20 ONNX Runtime + OpenGL 4.6 Compute Path-Traced Studio) toward **multi-engine physics interop (MuJoCo + OpenUSD + NVIDIA Omniverse / Isaac Sim)**, **next-generation World Models (online system-ID, TD-MPC2, visual RSSM)**, and **production-grade path-traced visualization**.

Because `rt_sim_core` is already strictly isolated behind `IPhysicsBackend` and the zero-dependency `SceneSnapshot` POD contract (with zero OpenGL/GLFW/ImGui symbols), every milestone below plugs cleanly into the existing architecture without rewriting the World Model stack or renderer.

---

## 1. Cross-Engine Ecosystem Bridge: MuJoCo, OpenUSD & NVIDIA Omniverse

Linking **Jolt Physics**, **MuJoCo**, and **NVIDIA Omniverse / Isaac Sim** works through a clean **three-layer bridge**—plus a mandatory **canonical frame-translation layer** to prevent silent coordinate/quaternion bugs.

```mermaid
flowchart TD
    USD["1. Unified Asset Layer\nOpenUSD (UsdPhysics + MjcPhysics)\nMJCF <-> USD via mujoco-usd-converter"]

    subgraph SIM["2. Multi-Backend Headless Core (rt_sim_core)"]
        FT["FrameTransform & Schema V2\nRH Y-up (xyzw) <-> Z-up (wxyz)\nRigid Bodies + Joints + Contact Wrenches"]
        JOLT["JoltPhysicsBackend (v1.0)\nStage 1 Ultra-Fast Nominal Rollouts"]
        MJ["MuJoCoBackend (libmujoco)\nStage 2 High-Precision Contact Oracle"]
        JOLT --> FT
        MJ --> FT
    end

    subgraph IPC["3. Runtime Streaming & Cloud Offload"]
        SHM["Shared Memory / gRPC / WebSocket\nSceneSnapshotV2 (~2-4 KB/frame)"]
        OMNI["NVIDIA Omniverse / Isaac Sim\n(Headless Local or Cloud GPU Server)"]
        SHM <--> OMNI
    end

    subgraph STUDIO["RealityTransformer Studio & World Model"]
        PY["rt_py (nanobind) -> PyTorch World Model\nGRU/Transformer Residual, TD-MPC2, Visual RSSM"]
        REN["rt_renderer (OpenGL 4.6 + Compute PT)\n+ rt_inference (C++ ONNX <1 ms CPU)"]
    end

    USD --> JOLT
    USD --> MJ
    USD --> OMNI
    USD --> REN
    FT --> PY
    FT --> SHM
    FT --> REN
    PY -->|"Frozen .onnx"| REN
```

### Layer 1: Unified Asset Layer via OpenUSD (`UsdPhysics` + `MjcPhysics`)
Instead of duplicating robot and environment descriptions per simulator, **OpenUSD** acts as the single source of truth across MuJoCo, Omniverse, and `RealityTransformer`:
- **MuJoCo OpenUSD support:** MuJoCo natively imports/exports OpenUSD stages, extends standard `UsdPhysics` with `MjcPhysics` schemas for MuJoCo-specific contact/actuator parameters, and provides an MJCF `SdfFileFormatPlugin` so `.xml` robot models mount directly as USD layers.
- **Converter tooling:** NVIDIA's OpenUSD Exchange SDK (`mujoco-usd-converter`) converts MJCF descriptions into standalone USD layers, while NVIDIA Isaac Sim ingests both MJCF and USD assets natively.
- **RealityTransformer USD ingestion:** Integrate a lightweight C++ USD loader (**TinyUSDZ** for minimal zero-Python build footprint, or Pixar **OpenUSD `pxr`** when full composition arcs are required) into `RealityTransformerScene` and `rt_sim_core` so collider primitives, articulated joint trees, and PBR visual meshes load from the exact same `.usd`/`.usda`/`.usdc` stage.

### Layer 2: Native C++20 `MuJoCoBackend` in `rt_sim_core`
Implementing a concrete `MuJoCoBackend` behind the existing `IPhysicsBackend` interface by linking directly against MuJoCo's C API (`libmujoco`):
- **Linear Ryzen 9 Multi-Core Scaling:** Allocate one `mjData` per parallel environment inside `VecEnvRunner` (sharing one immutable `mjModel` across threads!) to step generalized-coordinate contact dynamics at **50k–100k+ steps/sec** on CPU with zero GPU/VRAM footprint.
- **True Cross-Solver Sim-to-Sim Transfer:** Use **Jolt Physics** for ultra-fast Stage 1 nominal pretraining and **MuJoCo's** analytical generalized-coordinate contact solver as a **Stage 2 high-fidelity physics oracle**, streaming identical zero-copy `nanobind` buffers into PyTorch.
- **Required `rt_sim_core` Schema Upgrades (v1.2):**
  1. **Canonical `FrameTransform` Layer (Critical!):** Lock unit-tested conversion helpers before bridging engines:
     - `RealityTransformer`: Right-Handed **Y-up**, meters, quaternion **`(x, y, z, w)`** with canonical hemisphere `w >= 0`.
     - `MuJoCo`: Right-Handed **Z-up**, meters, quaternion **`(w, x, y, z)`** (`mjData::xquat`).
     - `OpenUSD / Isaac Sim`: Stage-defined `upAxis` (`Y` or `Z`, Isaac Sim defaults to **Z-up**) and `metersPerUnit`, with `GfQuatf` in `(w, x, y, z)`.
  2. **`SceneSnapshotV2` & Articulated `IPhysicsBackend` Extensions:** Extend `BodyPose` / `SceneSnapshot` (preserving full v1.0 backward compatibility) with optional `JointState` (`qpos`, `qvel`, actuator torque `tau`), `ContactSummary` (contact point, normal, impulse magnitude), and articulated robot creation APIs (multi-DOF hinges, ball joints, position/torque motors).

### Layer 3: Live Pose & Ghost Sync with Omniverse / Isaac Sim
Bridging `RealityTransformer` and Omniverse/Isaac Sim at runtime while respecting laptop hardware limits:
- **Lightweight Binary Streaming (`SceneSnapshot` IPC):** Stream compact `SceneSnapshot` + `GhostBodyPose` packets (~2–4 KB/frame) over POSIX shared memory (local), gRPC, or Omniverse Live Sync (`omni.usd`):
  - **Direction A (`RealityTransformer` → Omniverse):** Push live MuJoCo/Jolt rollouts and C++ ONNX ghost predictions into an Omniverse USD stage for RTX rendering or multi-agent collaboration.
  - **Direction B (`Isaac Sim` → `RealityTransformer`):** Run Isaac Sim **headless** (locally or on a cloud GPU server) as a physics/sensor backend and visualize ground-truth + World Model ghost overlays in `RealityTransformer Studio` at 60 FPS!
- **Hardware Discipline (Ryzen 9 8940HX / RTX 5060 8 GB VRAM / 16 GB System RAM):**
  - *Important RAM & VRAM note:* Full Omniverse/Isaac Sim GUI requires **32 GB RAM recommended** (16 GB is very tight even before opening a second renderer) and competes heavily with our GLSL 460 compute path tracer for **8 GB VRAM**.
  - **Recommended split:** Run **Jolt** and **MuJoCo (`libmujoco`)** locally on the 32-thread Ryzen 9 (CPU-only, <500 MB RAM, 0 MiB VRAM); run **Isaac Sim / GPU-batched Warp/MJX** either **headless** or on **remote/cloud GPUs** (streaming lightweight `SceneSnapshot` frames back to your local `RealityTransformer Studio`).

### Backend & Ecosystem Comparison Matrix

| Engine / Backend | Role in RealityTransformer | Scene Format | Bridge Mechanism | Laptop Footprint (16 GB RAM / 8 GB VRAM) |
| --- | --- | --- | --- | --- |
| **Jolt Physics (v1.0)** | High-throughput Stage 1 nominal data & rigid-body RL | Procedural / POD / USD | Native C++20 `IPhysicsBackend` | Negligible (CPU-only, <200 MB RAM) |
| **MuJoCo (`libmujoco`)** | High-precision articulated contact dynamics & Stage 2 cross-solver oracle | MJCF / OpenUSD (`MjcPhysics`) | Native C++20 `IPhysicsBackend` + shared `mjModel` | Negligible (CPU-only, <500 MB RAM) |
| **NVIDIA Omniverse / Isaac Sim** | Large-scale USD worlds, multimodal sensors, ecosystem interop | OpenUSD (`UsdPhysics`) | Shared memory / gRPC / USD Live Sync | Tight locally (keep headless or offload to cloud GPU; stream snapshots to local Studio) |

---

## 2. World Model & RL Research Roadmap (Beyond v1.0)

v1.0 proved sub-millimeter Stage 1 accuracy, World-Model MPPI beating SAC on `CartPole3D` (+42.8%), and **-97.5%** Hi-Fi drift reduction via Stage 2 residual adaptation. The next architectural leaps:

### A. Online System Identification via Recurrent / Sequence World Models (v1.5)
- **Gap in v1.0:** A single-step Markovian MLP ensemble cannot infer unobserved per-episode physics parameters (e.g., randomized mass, friction, surface slope, or Jolt vs. MuJoCo contact stiffness) from a single state $s_t$.
- **Upgrade:** Add a **GRU / Causal Transformer / SSM context encoder** consuming the last $L = 8\text{--}16$ transitions $(s_{t-L:t}, a_{t-L:t})$ to infer a latent physics context vector $c_t$ fed into the residual head $f_{\text{res}}(s_t, a_t, c_t)$.
- **Payoff:** Zero-shot rapid adaptation within 5–10 frames under full `--randomize` domain randomization and Jolt → MuJoCo transfer, with hidden state `h_t` exported cleanly as an extra ONNX I/O tensor for C++ `OnnxWorldModelRunner`.

### B. Closed-Loop Autonomous Neural Control Inside C++ Studio (v1.5)
- **Gap in v1.0:** `WorldModelBridge` runs live C++ ONNX *world-model ghost prediction* alongside a simple heuristic steering driver in `worldmodel_live`.
- **Upgrade:**
  1. Export the trained **SAC / TD-MPC2 policy + Q-value network** to ONNX (`policy.onnx`) alongside `world_model.onnx`, OR implement a fast **C++20 CPU/GPU MPPI shooting loop** directly over `OnnxWorldModelRunner` / batched LibTorch inference.
  2. Let users switch live inside `WorldModelPanel` between **Manual Keyboard Drive**, **SAC Policy**, **World-Model MPPI Planner**, and **Stage 1 vs. Stage 2 Residual World Model** side-by-side!

### C. Latent Visual & Multimodal World Models — DreamerV3 / RSSM (v2.0)
- **Architecture:** Close the loop between `rt_renderer` and `python/rt_wm`!
  - Use `RasterPreviewPass` (offscreen batched `64×64` or `128×128` RGB + Depth + Normal buffers via fast PBO or CUDA-OpenGL interop) to collect visual trajectories cleanly on the RTX 5060.
  - Train a **DreamerV3-style Latent RSSM** (`ImageEncoder → (h_t, z_t) → ImageDecoder + Reward + Continuation + Imagination Actor-Critic`) locally on RTX 5060 or on Google Colab GPUs using exported dataset shards.
  - Render **side-by-side Ground-Truth vs. Dreamed Pixel Rollouts** directly inside an ImGui viewport panel!
- **Sim-to-Real Visual Domain Randomization:** Pass saved trajectory rollouts through the **GLSL 460 Compute Path Tracer** with randomized HDRI lighting, materials, roughness, and camera intrinsics to generate photorealistic training frames for visual World Models.

### D. Articulated Robotics Benchmarks (v1.5–v2.0)
- Expand beyond `CartPole3D` and `RoverPusher3D` once `MuJoCoBackend` + `SceneSnapshotV2` land:
  - **Quadruped Locomotion** (12-DOF motorized joints, uneven terrain, Jolt → MuJoCo contact transfer)
  - **6/7-DOF Tabletop Manipulation Arm** (pick-and-place / pushing with contact wrench prediction & visual RSSM).

---

## 3. OpenGL 4.6 Studio & Path Tracer Roadmap

Elevating `cpp/rt_renderer` into a flagship real-time **World-Model IDE & Photorealistic Synthetic Data Studio**:

1. **World-Model Visual Debugging Tools (v1.2):**
   - **Multi-Step Ghost Trajectory Ribbons:** Render open-loop World Model rollouts ($t+1 \dots t+25$) as translucent 3D spline ribbons colored by per-step epistemic std (cyan → amber → magenta) so divergence over time is visible at a glance.
   - **Live Telemetry Graphs (`ImPlot`):** Dockable real-time scrolling plots of Position Drift (m), Epistemic Uncertainty, GT vs. Predicted Reward, and ONNX Inference Latency inside `WorldModelPanel`.
   - **Split-Screen / Diff Viewport Mode:** Side-by-side `RasterPBR | PathTraced` or `Stage 1 Zero-Shot Ghost vs. Stage 2 Residual Ghost` comparison slider!
2. **Compute Path Tracer Fidelity & Speed Upgrades (v1.5–v2.0):**
   - **Full Texture & Normal-Map Sampling in `pathtrace.comp`:** Bindless textures (`GL_ARB_bindless_texture` or `sampler2DArray`) so glTF/USD PBR assets render with full albedo, metallic-roughness, emissive, and normal maps inside the compute path tracer.
   - **HDRI Environment Importance Sampling:** Load `.hdr` / `.exr` sky domes with 2D marginal/conditional CDF importance sampling for photorealistic outdoor/studio illumination.
   - **Temporal SVGF / ReSTIR DI:** Upgrade from spatial-only A-Trous denoising to motion-vector reprojected **SVGF** (using rigid-body velocity from `SceneSnapshot` to compute exact per-pixel motion vectors!) for crisp interactive 60 FPS path tracing on the RTX 5060.
3. **Synthetic Dataset & Video Export Pipeline (v1.5):**
   - Headless batch renderer exporting synchronized **RGB (path-traced) + Depth + World Normals + Instance Segmentation + Optical Flow + `SceneSnapshot` JSON** + FFmpeg MP4 showcase videos straight from any saved rollout.
4. **Native Windows MSVC + CI Packaging (v1.2):**
   - Prebuilt GitHub Actions CI matrix verifying `linux-wsl-renderer` (`xvfb-run` + full E2E suite), `windows-msvc-release`, and Python `pytest` on every push, plus packaged release zips with `RealityTransformer.exe` + `onnxruntime.dll`.

---

## 4. Phased Execution Plan & Priority Order

| Phase | Target Version | Core Deliverables | Hardware Fit | Exit Verification Gate |
| --- | --- | --- | --- | --- |
| **Phase 5A** | **v1.2** | `FrameTransform` (Y-up/Z-up, `xyzw`/`wxyz`), `SceneSnapshotV2` (joints + contacts), `ImPlot` live drift/uncertainty graphs, multi-step 3D Ghost Trajectory Ribbons, Windows MSVC CI | 100% Local Laptop | Cross-convention round-trip unit tests (`<1e-6`), native Windows `.exe` launch + zero GL errors |
| **Phase 5B** | **v1.5** | Native C++20 **`MuJoCoBackend`** (`libmujoco`) in `rt_sim_core`, Recurrent **GRU/Transformer Residual World Model** (online system-ID), Closed-Loop C++ ONNX Policy / MPPI in Studio | 100% Local Laptop (CPU MuJoCo + RTX 5060 CUDA) | Jolt → MuJoCo cross-solver residual drift reduction $\ge 60\%$; autonomous C++ neural control solving `RoverPusher3D` live at 60 FPS |
| **Phase 6** | **v2.0** | **OpenUSD (`TinyUSDZ` / `pxr`)** unified asset loader (`UsdPhysics` + `MjcPhysics`), textured HDRI Compute Path Tracer + motion-vector **SVGF** denoiser, synthetic RGB-D dataset exporter, **DreamerV3 Visual RSSM** | Local Laptop + Optional Colab GPU for heavy visual RSSM | Same `.usd` robot loads identically in MuJoCo + `RealityTransformer`; visual RSSM imagines coherent 25-step 64×64 rollouts |
| **Phase 7** | **v3.0** | **Omniverse / Isaac Sim Live Bridge** (shared-memory / gRPC `SceneSnapshotV2` streaming + USD Live Sync), articulated Quadruped & 7-DOF Manipulation tasks | Local Studio + Headless/Cloud Isaac Sim | Live bi-directional pose & ONNX ghost streaming between Isaac Sim and `RealityTransformer Studio` at $\ge 30$ Hz within 8 GB local VRAM |
