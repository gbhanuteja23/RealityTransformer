# DevBlog: Teaching an Autonomous HAL Tejas Fighter Jet to Take Off & Land Inside RealityTransformer

> **Engine:** RealityTransformer (`C++20 / Jolt Physics v5.2.0 / PyTorch CUDA / ONNX Runtime / OpenGL 4.6 / OpenUSD`)  
> **Feature Milestone:** `HAL Tejas 6-DOF Flight Simulation, Neural Pilot & Stage 1/2 World Model`  
> **Hardware:** AMD Ryzen 9 8940HX + NVIDIA RTX 5060 Laptop (8 GB VRAM, WSL2/WSLg)

---

## 1. Overview: Why Build a 6-DOF Fighter Jet World Model?

Up through `v1.0.1`, RealityTransformer proved its decoupled **Headless C++20 Physics → Python CUDA World Model Training → Live C++ ONNX Runtime & OpenGL 4.6 Studio** architecture on ground robotics (`CartPole3D` and `RoverPusher3D`).

The next engineering challenge was far more demanding: **6-DOF delta-wing aerodynamics, tricycle landing-gear transitions, 3D crosswinds & turbulence gusts, and command-conditioned mission execution** — specifically teaching India's **HAL Tejas Mk1A** light combat aircraft to:

1. **Accelerate down a 4.5 km airbase runway** against rolling resistance, air drag, gravity, and wind,
2. **Rotate at liftoff speed and climb smoothly** into level cruise flight,
3. **Hold steady flight indefinitely** in interactive Studio mode until the human operator clicks **"COMMAND LANDING (L)"** (while triggering landing automatically at randomized airborne times during RL training),
4. **Execute a glideslope approach, delta-wing flare, gentle touchdown, and hydraulic wheel-braking rollout** to a full stop on the runway centerline, and
5. **Run a live Probabilistic World Model alongside Jolt** on CPU via ONNX Runtime (`~0.17–0.98 ms/step`, `0 MiB` GPU VRAM overhead) projecting an uncertainty-tinted holographic **Ghost Tejas** directly in the OpenGL 4.6 viewport at `70+ FPS`.

---

## 2. Live Mission Progression in RealityTransformer Studio

Every frame below was captured live in RealityTransformer Studio running **Jolt v5.2.0 6-DOF physics**, **`hal_tejas_pilot.onnx`** (autonomous neural flight pilot), **`hal_tejas_hifi_wm.onnx`** (Stage 2 High-Fidelity World Model), and **OpenGL 4.6 Raster PBR** with real Poly Haven CC0 airbase textures and the 1:1 SI-scale HAL Tejas glTF airframe.

### Phase 1 — Ground Roll & Takeoff (`t = 2.53 s`, `55 kt`, `100% Throttle`)

![HAL Tejas Ground Roll & Takeoff in RealityTransformer Studio](images/tejas_01_takeoff_ground_roll.jpg)

*At `Step 152 (t = 2.53 s)`, the trained ONNX pilot applies `100%` afterburner throttle (`84 kN`) straight down the CC0 asphalt runway centerline (`Airspeed: 28.4 m/s / 55 kt`, `AoA: -1.0°`, `71.8 FPS`). Notice the live orange windsock to the left leaning into the `5.0 m/s` `145°` wind, the four emissive PAPI approach lights, the ATC Control Tower with its rotating radar bar, the fighter hangars, and the live `HAL_Tejas_6DOF (Live) (Y-up | 81 prims)` OpenUSD hierarchy docked on the right.*

### Phase 2 — Rotation, Liftoff & Climb (`t = 12.65 s`, `169 kt`, `33.8 m AGL`)

![HAL Tejas Airborne Climb in RealityTransformer Studio](images/tejas_02_climb_airborne.jpg)

*Passing rotation speed (~`56–60 m/s`), the neural pilot smoothly pitches up on the main gear, lifts off cleanly via delta-wing lift + ground effect, and climbs steadily (`Altitude AGL: 33.8 m`, `Vertical Spd: +5.0 m/s`, `AoA: +4.7°`, `Airspeed: 87.2 m/s / 169 kt`, `Throttle: 41% [AIRBORNE]`). The pilot holds level cruise along the extended runway corridor indefinitely while `landing_cmd = 0` (`ONNX CPU: WM 0.96 ms | Pilot 0.20 ms`).*

### Phase 3 — On-Demand Glideslope Approach & Flare (`t = 33.63 s`, `137 kt`, `10.9 m AGL`)

![HAL Tejas Glideslope Approach & Flare after Command Landing](images/tejas_03_approach_flare.jpg)

*Clicking **"COMMAND LANDING (L)"** (turning the button amber: `LANDING ACTIVE - Go Around (L)`) flips `landing_cmd` from `0 → 1` in the live observation vector. Without swapping models or scripts, the unified command-conditioned pilot immediately throttles back (`13%`), descends along a smooth glideslope (`Vertical Spd: -3.7 m/s`), and pitches into an authentic high-alpha delta-wing flare (`AoA: +11.7°` at `10.9 m AGL`, `74.4 FPS`) right before touchdown.*

### Phase 4 — Touchdown, Wheel Braking & Full Stop (`t = 70.05 s`, `0% Throttle`, `LANDED & STOPPED`)

![HAL Tejas Landed and Stopped on Runway Centerline](images/tejas_04_landed_stopped.jpg)

*After a soft touchdown, the pilot cuts thrust to `0%`, deploys speedbrake drag and hydraulic wheel brakes, tracks the centerline with nosewheel steering, and rolls to a complete standstill (`Phase: LANDED & STOPPED`, `Altitude AGL: 0.0 m`, `Vertical Spd: +0.0 m/s`, `Airspeed: 4.3 m/s` purely from the live `5.0 m/s` headwind component across the parked wings!). Clicking the amber button again commands an instant Go-Around.*

### Holographic Ghost World Model Overlay (Aligned glTF Hierarchy)

![HAL Tejas Live Ground-Truth vs Aligned Holographic Ghost World Model](images/tejas_05_ghost_worldmodel_overlay.png)

*With **"Show World-Model Ghost Tejas"** enabled, RealityTransformer renders a translucent shared-mesh Ghost Tejas driven purely by autoregressive open-loop rollouts of `hal_tejas_hifi_wm.onnx` (re-anchored every `25` steps). Its color shifts dynamically from **Cyan** (high ensemble confidence) through **Amber** to **Magenta** (high epistemic uncertainty under turbulent wind gusts).*

---

## 3. End-to-End System Architecture

RealityTransformer maintains a strict three-tier architectural boundary: **`cpp/rt_sim_core`** and **`cpp/rt_usd`** have **zero graphics symbols** (verified via `nm`), **`python/rt_wm`** handles GPU-accelerated training and ONNX export over zero-copy `nanobind` buffers, and **`cpp/rt_inference` + `cpp/rt_renderer`** deploy frozen `.onnx` graphs on CPU while dedicating 100% of GPU VRAM to OpenGL 4.6 PBR & Compute Path Tracing.

```mermaid
flowchart LR
    subgraph Core["1. Headless C++20 Simulation Core (Zero OpenGL/GLFW/ImGui)"]
        JOLT["Jolt Physics v5.2.0\nDeterministic 6-DOF Body"]
        AERO["Delta-Wing Aero + 3D Wind/Gusts\n+ Tricycle Gear Friction & Brakes"]
        ENV["HalTejasFlight3DEnv\n26-D raw obs | 4-D ctrl | landing_cmd"]
        VEC["VecEnvRunner\nMulti-Threaded Contiguous Buffers"]
        JOLT <--> AERO <--> ENV --> VEC
    end

    subgraph Py["2. Python CUDA Training & Export (RTX 5060)"]
        NB["nanobind _rt_core\nZero-Copy NumPy Views"]
        WRAP["RTVectorEnv (28-D rot6d)\nAuto landing_cmd Trigger"]
        PILOT_TR["Interactive DAgger + SAC-BC\nNormalizedSquashedActor"]
        WM1["Stage 1 K=5 Probabilistic\nDynamics Ensemble (Nominal)"]
        WM2["Stage 2 Residual Adapter\nf_hifi = f_base_frozen + f_res"]
        ONNX["Opset-17 ONNX Export\n& Numerical Parity Fixtures"]
        NB --> WRAP --> PILOT_TR --> ONNX
        WRAP --> WM1 --> WM2 --> ONNX
    end

    subgraph Studio["3. C++20 ONNX Runtime & OpenGL 4.6 Studio"]
        ORT_P["OnnxPolicyRunner\nCPU EP (~0.20 ms, 0 MiB VRAM)"]
        ORT_W["OnnxWorldModelRunner\nCPU EP (~0.17 ms, 0 MiB VRAM)"]
        BRIDGE["WorldModelBridge\nHAL Tejas glTF + Shared-Mesh Ghost\n+ CC0 Airbase + PAPI + Windsock"]
        UI["ImGui Flight Studio & Stage Panel\nCommand Landing (L) | Live Sliders\nChase / Tower / Wingtip / Free Cam"]
        USD["cpp/rt_usd StageManager\nhal_tejas_airbase.usda + UDP Bridge"]
        ORT_P --> BRIDGE
        ORT_W --> BRIDGE
        UI <--> BRIDGE
        BRIDGE <--> USD
    end

    VEC <-->|"Zero-Copy Buffers"| NB
    ONNX -.->|"hal_tejas_pilot.onnx"| ORT_P
    ONNX -.->|"hal_tejas_hifi_wm.onnx"| ORT_W
    VEC <-->|"Live 60 Hz Step"| BRIDGE
```

### Subsystem Directory Map

| Subsystem | Key Files | Role |
|---|---|---|
| **Headless 6-DOF Sim Core** | [hal_tejas_env.hpp](../cpp/rt_sim_core/include/rt_sim/hal_tejas_env.hpp), [hal_tejas_env.cpp](../cpp/rt_sim_core/src/hal_tejas_env.cpp), [physics_backend.hpp](../cpp/rt_sim_core/include/rt_sim/physics_backend.hpp), [jolt_backend.cpp](../cpp/rt_sim_core/src/jolt_backend.cpp) | 6-DOF Jolt rigid body, delta-wing aerodynamics, 3D wind/gusts, gear friction/braking, live gravity/wind updates, `landing_cmd` state machine. |
| **Zero-Copy C++/Python Bridge** | [bindings.cpp](../cpp/rt_py/bindings.cpp), [gym_wrapper.py](../python/rt_wm/envs/gym_wrapper.py), [rotation6d.py](../python/rt_wm/data/rotation6d.py) | `nanobind` `_rt_core` bindings, `EnvKind.HalTejasFlight3D`, `set_command_flag`, 26-D ↔ 28-D continuous 6D-rotation encoding. |
| **CUDA Training & ONNX Export** | [train_hal_tejas.py](../python/rt_wm/cli/train_hal_tejas.py), [onnx_export.py](../python/rt_wm/models/onnx_export.py), [dynamics_ensemble.py](../python/rt_wm/models/dynamics_ensemble.py), [residual_adapter.py](../python/rt_wm/models/residual_adapter.py) | Trains normalized Neural Flight Pilot, Stage 1 Nominal World Model, and Stage 2 Hi-Fi Residual World Model; verifies ONNX parity and stages binaries. |
| **Standalone C++ ONNX Inference** | [world_model_runner.hpp](../cpp/rt_inference/include/rt_infer/world_model_runner.hpp), [world_model_runner.cpp](../cpp/rt_inference/src/world_model_runner.cpp) | `OnnxPolicyRunner` (`hal_tejas_pilot.onnx`) + `OnnxWorldModelRunner` & `decode_tejas_ghost` (`hal_tejas_hifi_wm.onnx`) on CPU EP. |
| **Airbase Assets & OpenUSD** | [fetch_airbase_assets.py](../scripts/fetch_airbase_assets.py), [hal_tejas_airbase.usda](../cpp/rt_renderer/assets/stages/hal_tejas_airbase.usda), [StageStudioOutput.cmake](../cpp/rt_renderer/cmake/StageStudioOutput.cmake) | Poly Haven CC0 PBR textures, ICAO runway markings, `ATTRIBUTION.md`, flattened `#usda 1.0` stage, automatic CMake asset staging. |
| **OpenGL 4.6 Studio & Flight UI** | [WorldModelBridge.h](../cpp/rt_renderer/src/worldmodel/WorldModelBridge.h), [WorldModelBridge.cpp](../cpp/rt_renderer/src/worldmodel/WorldModelBridge.cpp), [WorldModelPanel.cpp](../cpp/rt_renderer/src/editor/WorldModelPanel.cpp), [main.cpp](../cpp/rt_renderer/src/main.cpp) | glTF + texture loading, cloned shared-mesh Ghost hierarchy, dynamic PAPI lights & windsock, Flight HUD, live physics sliders, 4 camera modes, `L` hotkey. |

---

## 4. Deep Dive: 6-DOF Flight Physics & Aerodynamics (`cpp/rt_sim_core`)

### Real-World HAL Tejas Mk1A Parameters & Coordinate System

Inspecting the local `hal_tejas/scene.gltf` mesh confirmed it is authored at **1:1 real-world SI scale** in Right-Handed Y-up coordinates:
- **Wingspan:** `8.215 m` (`±X` axis, `+X` port wing, `-X` starboard wing)
- **Length:** `12.913 m` (`+Z` forward nose at `+9.75 m`, exhaust nozzle at `-3.16 m`)
- **Height:** `4.368 m` (`+Y` up, tires resting cleanly on `y = 0.00 m`)
- **Takeoff Gross Mass:** $m = 8{,}500\text{ kg}$, **Wing Area:** $S = 38.4\text{ m}^2$, **Mean Chord:** $\bar{c} = 4.60\text{ m}$, **Max Afterburner Thrust:** $T_{\max} = 84{,}000\text{ N}$ (GE F404-IN20 class, $\text{T/W} \approx 1.01$).

### Engineering Lesson: The Landing-Gear Wheelbase Collider

During early CTest validation (`test_hal_tejas`), an interesting physics bug emerged: when the Jolt collider used the full fuselage bounding box (`half_extents = {4.10, 1.55, 6.45}`), the jet accelerated past `82 m/s` yet refused to lift off (`max_alt = 0.017 m`).

**Root cause:** A flat-bottom rigid box `12.9 m` long resting on a runway requires overcoming a tail-edge normal reaction lever arm of $83\text{ kN} \times 6.45\text{ m} \approx 535\text{ kN}\cdot\text{m}$ just to pitch nose-up — far exceeding realistic elevator torque! On a real HAL Tejas, the **main landing gear wheels sit right near the CG** (`3.6 m` track $\times$ `2.9 m` wheelbase). Updating the Jolt collider to the authentic tricycle gear footprint (`half_extents = {1.80, 1.55, 1.45}`) while keeping the full-size `8.2 m × 12.9 m` glTF visual mesh resolved it immediately: the jet now pivots effortlessly on its main gear at $V_R \approx 56\text{–}60\text{ m/s}$ and flares cleanly on touchdown!

### Aerodynamic Force & Moment Equations

At every `60 Hz` step (1 collision substep in Nominal, 4 substeps in High-Fidelity):

1. **Instantaneous 3D Wind + Stage 2 Dryden-Like Gusts:**
   $$\mathbf{w}(t) = \mathbf{w}_{\text{base}} + \sigma_{\text{gust}} \cdot \mathbf{g}_{\text{harmonic}}(t; \boldsymbol{\phi}_{\text{seed}})$$
   The air-relative velocity transformed into body frame via $R^T = q^{-1}$ is $\mathbf{v}_{\text{air}}^{b} = R^T(\mathbf{v}_{\text{world}} - \mathbf{w}(t))$, yielding dynamic pressure $q_{\text{dyn}} = \tfrac{1}{2}\rho|\mathbf{v}_{\text{air}}^b|^2$, angle of attack $\alpha = \text{atan2}(-v_{\text{air},y}^b, \max(v_{\text{air},z}^b, 1))$, and sideslip $\beta = \text{atan2}(v_{\text{air},x}^b, \max(v_{\text{air},z}^b, 1))$.

2. **Delta-Wing Lift Polar, Stall & Ground Effect:**
   $$C_L(\alpha) = \big(0.14 + 3.20\,\alpha\big)\cdot f_{\text{stall}}(\alpha) \cdot \big(1 + 0.25\,e^{-h_{\text{AGL}}/4.2}\big)$$
   Delta wings sustain high-alpha vortex lift up to $\alpha_{\text{stall}} \approx 27.5^\circ$ (`0.48 rad`) before smooth cosine post-stall rolloff, and experience pronounced ground-effect cushioning within `~4 m` of the runway during takeoff rotation and landing flare.

3. **Drag Polar & Speedbrakes:**
   $$C_D(\alpha, \beta) = s_{\text{drag}} \cdot \big(0.024 + 0.14\,C_L^2 + 0.25\,\beta^2 + C_{D,\text{speedbrake}}\big)$$
   When `landing_cmd = 1` and throttle is pulled back (`u_thr < -0.25`), speedbrake drag engages automatically to bleed airspeed on final approach and rollout.

4. **3-Axis Stability, Rotational Damping & Control Surfaces (RH Y-Up):**
   - **Pitch (`-X` for nose-up):** $M_x = q_{\text{ctrl}} S \bar{c}\big(-0.01 + 0.36\,\alpha - 3.8\frac{\omega_x \bar{c}}{2V} - 0.78\,u_{\text{pitch}}\big)$
   - **Roll (`+Z` for right-wing-down):** $M_z = q_{\text{ctrl}} S b\big(0.14\,\beta - 3.8\frac{\omega_z b}{2V} + 0.36\,u_{\text{roll}}\big)$
   - **Yaw (`-Y` for nose-right):** $M_y = q_{\text{ctrl}} S b\big(0.38\,\beta - 3.2\frac{\omega_y b}{2V} - 0.22\,u_{\text{yaw}}\big)$

5. **Tricycle Landing Gear Contact Physics:**
   While on the runway (`h_AGL <= 0.22 m`), explicit normal-load tire equations compute rolling resistance ($\mu_{\text{roll}} N$), proportional hydraulic wheel brakes ($\mu_{\text{brake}} = 0.72\,\mu_{\text{ground}}\,\text{brake} \cdot N$ when `landing_cmd = 1` and throttle is pulled below `-0.15`), lateral cornering grip preventing ice-skating under crosswinds, nosewheel steering, and a gear roll-leveling spring.

---

## 5. Observation/Action Contract & Unified `landing_cmd` Design

Defined formally in [docs/schema/state_action_v1.json](../docs/schema/state_action_v1.json):

| Slice (Raw 26-D) | Slice (Encoded 28-D) | Meaning | Units |
|---|---|---|---|
| `[0..2]` | `[0..2]` | Jet position `(x_m, altitude_agl_m, z_km)` | `m`, `m`, `km` |
| `[3..6]` | **`[3..8]`** | Raw canonical quat `(qx,qy,qz,qw)` → **6D continuous rotation** | `unitless` |
| `[7..9]` | `[9..11]` | World linear velocity `(vx, vy, vz)` | `m/s` |
| `[10..12]` | `[12..14]` | World angular velocity `(wx, wy, wz)` | `rad/s` |
| `[13..15]` | `[15..17]` | Instantaneous 3D wind vector `(wx, wy, wz)` | `m/s` |
| `[16..20]` | `[18..22]` | `(airspeed, aoa_rad, sideslip_rad, vertical_speed, on_ground)` | SI |
| `[21..25]` | `[23..27]` | `(landing_cmd, target_alt_m, target_speed_mps, centerline_err_m, phase_norm)` | mixed |

**Action Space (4-D in `[-1, 1]`):** `[throttle/brake, pitch_elevator, roll_aileron, yaw_rudder]`.

### Bridging Hands-Free RL Training with Studio's "COMMAND LANDING" Button

Rather than training two separate policies with brittle handoff logic, a single binary command channel `landing_cmd` (`obs[23]` in 28-D space) governs the entire mission:
- **During RL Training (`AutoLandingTrigger = 1`):** After the jet lifts off and climbs above `20 m AGL`, each episode automatically flips `landing_cmd: 0 → 1` after a seeded random cruise duration (`3.5–6.5 s`), and 25% of training episodes spawn directly on final approach with `landing_cmd = 1` so the pilot and World Model see dense flare/touchdown trajectories without any human input.
- **In RealityTransformer Studio (`AutoLandingTrigger = 0`, `MixedApproachSpawns = 0`):** Every episode starts cleanly at the runway threshold (`z = 0`). After takeoff and climb, `landing_cmd` remains `0` indefinitely so the jet cruises smoothly along the 4,500 m corridor until you click **"COMMAND LANDING (L)"** or press `L`, which calls `VecEnvRunner::set_command_flag(0, TejasCommandFlag::LandingCommand, 1.0f)` live!

---

## 6. How the `.onnx` Models Are Trained & Exported (`python/rt_wm`)

All three ONNX artifacts are trained on the RTX 5060 GPU via a single reproducible script ([train_hal_tejas.py](../python/rt_wm/cli/train_hal_tejas.py)) using **~45 MiB peak CUDA VRAM** for evaluation / `< 500 MiB` during training:

```powershell
.\run.ps1 train-tejas
# Equivalent: .venv/bin/python -u -m rt_wm.cli.train_hal_tejas --device cuda --out runs/hal_tejas
```

### Model 1: `hal_tejas_pilot.onnx` — Command-Conditioned Neural Flight Pilot

**Architecture (`NormalizedSquashedActor`):**
- **Input:** `state` `[B, 28]` (continuous 6D-rotation observation)
- **Embedded Normalization Layer:** `x = (state - obs_mean) / obs_std` stored as PyTorch `register_buffer` constants directly inside the ONNX graph!
  - *Why this mattered:* Our first unnormalized SAC experiment struggled (`eval_ret = 765`) because flight observations span 3 orders of magnitude (`airspeed ≈ 85 m/s`, `alt ≈ 60 m` vs. `aoa ≈ 0.08 rad`, `rot6d ≈ 1.0`). Baking standardization inside the ONNX graph dropped action loss from `0.021` to **`0.00063`** while requiring zero extra normalization logic in C++.
- **Trunk:** `Linear(28 → 256) → SiLU → Linear(256 → 256) → SiLU → Linear(256 → 128) → SiLU → Linear(128 → 4) → tanh`
- **Output:** `action` `[B, 4]` in `[-1, 1]`

**Training Procedure (Interactive DAgger + Conservative SAC-BC RL):**
1. **Round 0 Seed Rollouts:** Collects `53,742` noisy flight transitions across 16 parallel Jolt Nominal (`wind = 0`) and High-Fidelity (`crosswind ±7 m/s`, `headwind -8..+5 m/s`, `gusts 3.5 m/s`, wet/dry friction & mass randomization) environments using an exploratory fly-by-wire teacher (`σ = 0.10–0.12`), and fits `(obs_mean, obs_std)`.
2. **4 Rounds of On-Policy DAgger + SAC-BC Optimization:** In each round, a Twin-Q Critic (`TwinQCritic`) updates on real Jolt replay transitions via Bellman targets while the normalized actor jointly optimizes smooth action supervision + conservatively weighted Q-gradient improvement (`a_loss = smooth_l1 - q_weight * Q / |Q|`). Between rounds, the **neural pilot itself flies** 16 parallel Nominal + High-Fidelity Jolt jets (`noise_std = 0.05`) to collect on-policy recovery trajectories and eliminate covariate shift.
3. **Deterministic Opset-17 ONNX Export (`export_sac_pilot_onnx`):** Wraps `tanh(mean)` into an opset-17 graph and verifies numerical parity against PyTorch in Python `onnxruntime` (**max abs diff `8.34e-07`**).

**Trained Pilot Evaluation (8 fresh full-mission episodes each):**
- **Nominal:** **100% Takeoff**, **100% Touchdown** (`2.10 m/s` sink rate), Mean Return **`6,589 ± 98`**.
- **High-Fidelity (Crosswinds + Dryden Gusts + Wet/Dry Runway):** **100% Takeoff**, **100% Touchdown** (`0.14 m/s` sink rate), Mean Return **`5,461 ± 332`**.

---

### Model 2: `hal_tejas_nominal_wm.onnx` — Stage 1 Probabilistic Dynamics Ensemble

**Architecture (`ProbabilisticDynamicsEnsemble`):**
- **Inputs:** `state` `[B, 28]`, `action` `[B, 4]`
- **Core:** Vectorized $K=5$ neural ensemble (`EnsembleLinear` via batched matrix multiplication `torch.bmm`) with 3 hidden layers of width `256` + `SiLU`, embedded `RunningNormalizer` for inputs and state deltas, and differentiable **Gram-Schmidt SO(3) projection** (`normalize_env_state_torch`) keeping predicted 6D rotations strictly orthonormal during multi-step rollouts.
- **Outputs:** `next_state_mean` `[B, 28]`, `next_state_epistemic_std` `[B, 28]` (inter-member disagreement across all $K=5$ models), `pred_reward` `[B, 1]`, `pred_done_prob` `[B, 1]`.

**Training Procedure:**
- Trained on `109,506` Nominal 6-DOF Jolt transitions (`54` train / `10` val episodes) with **independent per-member bootstrap permutations** (creating genuine epistemic disagreement), **Gaussian Negative Log-Likelihood (NLL)** with learned log-variance bounds, reward MSE, done BCE, and a **6-step autoregressive rollout consistency curriculum** (`rollout_weight = 0.5`).
- **Measured Open-Loop Accuracy:** **`0.0019 m`** (1-step), **`0.0189 m`** (10-step), **`0.0488 m`** (25-step), **`0.0920 m`** (40-step) — sub-10 cm open-loop prediction over 40 steps of `85 m/s` fighter flight!

---

### Model 3: `hal_tejas_hifi_wm.onnx` — Stage 2 High-Fidelity Residual Physics Adapter

When the Nominal World Model is evaluated zero-shot under randomized **Stage 2 High-Fidelity** conditions (strong crosswinds `±7 m/s`, Dryden gusts `3.5 m/s`, `1.15×` drag, randomized mass/CoM and wet/dry runway friction), multi-step drift diverges sharply (`1,955.8 m` at 25 steps).

**Architecture (`ResidualPhysicsWorldModel`):**
$$f_{\text{hi-fi}}(s, a) = f_{\text{base}}^{\text{frozen}}(s, a) + f_{\text{res}}\big(s_{\text{norm}},\, a,\, \Delta \hat{s}_{\text{base}}\big)$$
- Freezes 100% of Stage 1 weights (`requires_grad = False`) and attaches a compact, zero-initialized $K=5$ residual ensemble (`res_hidden_dim = 128`, 2 layers) trained on just `22,000` High-Fidelity transitions (`50` epochs).
- **Result:** Cuts 25-step Hi-Fi open-loop drift from `1,955.8 m` → **`102.6 m` (-94.8%)** and 40-step drift from `3,865.2 m` → **`175.7 m` (-95.5%)**, while preserving calibrated epistemic uncertainty!

| Stage 2 High-Fidelity Residual Drift Reduction (`-94.8%` @ 25 steps) | Stage 2 Epistemic Uncertainty Calibration |
| :---: | :---: |
| ![HAL Tejas Stage 2 High-Fidelity Residual Drift Comparison](images/tejas_stage2_hifi_comparison.png) | ![HAL Tejas Epistemic Uncertainty Calibration](images/tejas_stage2_calibration.png) |

All trained `.onnx` models, parity fixtures (`tejas_parity_fixture.bin`), and replay trajectories (`tejas_ghost_trajectory_hifi.json`) are automatically staged into `build/bin/examples/` at the end of training.

---

## 7. How RealityTransformer Uses the Trained `.onnx` Models Live at Runtime

Every `60 Hz` frame inside `WorldModelBridge::StepLive`, RealityTransformer executes **both** frozen ONNX graphs natively in C++20 on **`CPUExecutionProvider`** (`intra_op_threads = 2`), guaranteeing **`0 MiB` GPU VRAM contention** with OpenGL 4.6 rendering:

```mermaid
sequenceDiagram
    participant UI as ImGui Flight Studio / Hotkey L
    participant Bridge as WorldModelBridge (C++20)
    participant Pilot as OnnxPolicyRunner (hal_tejas_pilot.onnx)
    participant WM as OnnxWorldModelRunner (hal_tejas_hifi_wm.onnx)
    participant Jolt as Jolt HalTejasFlight3DEnv
    participant GL as OpenGL 4.6 Viewport + StagePanel

    UI->>Bridge: Live Sliders (Wind, Drag, Friction, Gravity) & Command Landing (L)
    Bridge->>Jolt: set_physics_regime() / set_command_flag(LandingCommand)
    Bridge->>Bridge: Encode 26-D Jolt obs -> 28-D rot6d (curEnc28)
    alt Autonomous Mode (Default)
        Bridge->>Pilot: act(curEnc28) [CPU EP ~0.20 ms]
        Pilot-->>Bridge: action[4] (throttle/brake, pitch, roll, yaw)
    else Manual Keyboard Override
        UI-->>Bridge: W/S/A/D/Q/E + Shift/Ctrl -> action[4]
    end
    Bridge->>Bridge: Re-anchor Ghost state every N=25 steps + sync live wind & landing_cmd
    Bridge->>WM: step(m_GhostState, action) [CPU EP ~0.17 ms]
    WM-->>Bridge: next_state_mean[28], epistemic_std[28], pred_reward
    Bridge->>Jolt: step(action) -> advance 6-DOF Jolt physics
    Jolt-->>Bridge: SceneSnapshot (ground-truth jet pose + telemetry)
    Bridge->>WM: decode_tejas_ghost() -> Gram-Schmidt rot6d -> GhostBodyPose
    Bridge->>GL: Update HAL_Tejas_Root, HAL_Tejas_Ghost_Root, Tint, Windsock, PAPI, Radar, Camera
```

### Runtime Highlights inside `cpp/rt_renderer`

1. **Sub-Millisecond C++ Inference (`rt_infer_verify`, 1,000 iterations):**
   - `hal_tejas_hifi_wm.onnx`: **`0.169 ms / step`** standalone (`0.76–1.26 ms` inside live Studio alongside OpenGL 4.6), `next_state_mean` max diff `1.40e-04`, `pred_done_prob` diff `5.8e-22`.
   - `hal_tejas_pilot.onnx`: **`0.18–0.28 ms / step`** live in Studio (`8.34e-07` Python parity).
2. **Ghost State Synchronization & Re-Anchoring:**
   - Every `m_ReanchorEvery` steps (live-tunable `5–60` via the **Ghost Horizon** slider), `m_GhostState` resets to the true Jolt state so multi-step open-loop drift remains cleanly legible.
   - Between re-anchors, `m_GhostState` advances autoregressively purely from `OnnxWorldModelRunner::step`, while injecting the live operator's wind vector (`[15..17]`) and `landing_cmd` (`[23..25]`) so the Ghost responds instantaneously when you adjust wind sliders or press `L`.
3. **Zero-VRAM-Overhead Shared-Mesh Ghost Cloning:**
   - Sketchfab's `hal_tejas/scene.gltf` uses a 10-node parent hierarchy (`Sketchfab_model → fbx → RootNode → body → Object_4 → body_HAL_Tejas_0`) containing axis-conversion matrices.
   - `WorldModelBridge::BuildHalTejasAirbaseScene` clones the exact parent-child node hierarchy under `HAL_Tejas_Ghost_Root` while reusing the **identical GPU mesh indices** (`body_HAL_Tejas_0` and `glass_HAL_Tejas_glass_0`) bound to the translucent `WorldModelGhost` material. This guarantees exact orientation alignment with zero duplicate geometry memory!
4. **Live Environment & Camera Coupling:**
   - **PAPI Approach Lights:** 4 emissive spheres left of the threshold dynamically switch between white and red based on the jet's live glide angle relative to `{2.5°, 3.0°, 3.5°, 4.0°}`.
   - **Live Windsock:** Rotates smoothly to point downwind along `windDirDeg` and inflates upward proportionally to `windSpeedMps`.
   - **4 Camera Modes:** `Chase Cam` (spring-damped behind/above jet), `Runway Tower` (tracking from ATC tower cab), `Wingtip Cam` (over-shoulder fighter action cam), and `Free Fly` (standard Studio `WASD + RMB`).
   - **OpenUSD Stage Mirroring:** Every frame updates the docked `Stage` panel (`HAL_Tejas_6DOF (Live) | 81 prims`), gating manual transform edits with `"Driven by Jolt Simulation"` while paused inspection or `.usda` export (`Stage → Save / Export Viewport as .usda`) works anytime.

---

## 8. Verified Test Suites & Benchmarks

| Suite / Benchmark | Command | Result |
|---|---|---|
| Headless Sim Core CTest (`rt_sim_determinism`, `rt_sim_regimes`, `rt_sim_hal_tejas`, `RT_UsdCoreTests`) | `ctest --preset linux-wsl-release` | **4/4 PASSED** |
| Zero OpenGL/GLFW/ImGui symbols in `librt_sim_core.a` | `nm librt_sim_core.a \| grep -iE 'glfw\|imgui\|glDraw\|glGen'` | **PASSED (`0` symbols)** |
| Python Unit & ONNX Parity (`test_hal_tejas`, `test_rotation6d`, `test_gym_bridge`) | `.venv/bin/pytest python/tests/test_hal_tejas.py ... -v` | **8/8 PASSED** |
| C++ ONNX Runtime Benchmark (`hal_tejas_hifi_wm.onnx`, 1000 iters) | `rt_infer_verify --model hal_tejas_hifi_wm.onnx ...` | **`0.169 ms / step` CPU (`0 MiB` VRAM)** |
| Renderer Unit Tests (`RT_UsdCoreTests`, `M1_UnitTests`, `M2_SceneTests`, `M3_PathTracerTests`) | `ctest --test-dir build/linux-wsl-renderer -L unit` | **4/4 PASSED** |
| Studio M5 ImGui Editor E2E (`F19_*`, `P24`, `P25`) | `xvfb-run ctest -L "viewport_editor\|pairwise_tier3"` | **11/11 PASSED** |
| Live Interactive Studio Frame Rate (`WSLg NVIDIA RTX 5060`) | `.\run.ps1 studio-tejas` | **`68–75 FPS`** (`13.4–14.6 ms/frame`) |
| OpenUSD Airbase Stage Load (`hal_tejas_airbase.usda`) | `--stage build/bin/stages/hal_tejas_airbase.usda` | **PASSED (`21 prims`, `5 materials`, `upAxis=Y`)** |

---

## 9. Quickstart Commands

```powershell
# 1. Fly the trained HAL Tejas 6-DOF Fighter Jet in RealityTransformer Studio:
.\run.ps1 studio-tejas

# 2. Retrain the Neural Flight Pilot + Stage 1 & Stage 2 World Models on CUDA:
.\run.ps1 train-tejas

# 3. Inspect the OpenUSD Airbase Stage directly:
#    Inside Studio: Stage -> Built-in Sample Stages -> HAL Tejas Airbase (Y-up .usda)
#    Or switch live anytime: Stage -> Built-in Sample Stages -> HAL Tejas Flight (Live Jolt + ONNX)
```

---

## 10. Asset Attribution

- **HAL Tejas 3D Model (`cpp/rt_renderer/assets/models/hal_tejas/`):** *This work is based on "HAL Tejas" (https://sketchfab.com/3d-models/hal-tejas-fd95c85e2452490cbe32f80175498441) by `dimal965` (https://sketchfab.com/dimal965) licensed under [CC-BY-4.0](http://creativecommons.org/licenses/by/4.0/).*
- **Airbase PBR Textures (`cpp/rt_renderer/assets/airbase/textures/`):** CC0 1.0 Public Domain asphalt, concrete, and grass textures via [Poly Haven](https://polyhaven.com/textures), with procedural ICAO runway markings composited by [scripts/fetch_airbase_assets.py](../scripts/fetch_airbase_assets.py) (full provenance in [ATTRIBUTION.md](../cpp/rt_renderer/assets/airbase/ATTRIBUTION.md)).
