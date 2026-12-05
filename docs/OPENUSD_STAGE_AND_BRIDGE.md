# OpenUSD (`.usda`) Shared Scene Schema & C++/Python State Bridge (`v1.0.1`)

**RealityTransformer v1.0.1** adopts flattened **OpenUSD ASCII (`#usda 1.0`)** as its canonical, cross-engine scene schema and pairs it with a lightweight **C++/Python State Bridge** (`nanobind` + binary UDP streaming). Instead of attempting to re-implement MuJoCo or PhysX solvers inside Jolt, external robotics simulators and PyTorch World Models share the exact same `.usda` stage and stream live prim transforms and uncertainty-tinted Ghost overlays into **RealityTransformer Studio** at 60 FPS.

![RealityTransformer Studio — Stage Menu & Live OpenUSD Prim Hierarchy](images/studio_v101_stage_menu.jpg)

---

## 1. Zero-Dependency Native C++20 `rt_usd` Library (`cpp/rt_usd/`)

`cpp/rt_usd` is strictly isolated from OpenGL, GLFW, and ImGui (`0` graphics symbols verified via `nm`), compiles offline in seconds on both Linux/WSL2 and Windows MSVC, and is linked cleanly by both `cpp/rt_py` (`_rt_core`) and `cpp/rt_renderer`.

### Spec-Compliant `#usda 1.0` Schema Support
- **Header Metadata:** `upAxis` (`"Y"` or `"Z"`), `metersPerUnit`, `defaultPrim`.
- **Geometry Prims (`UsdGeom`):** `Xform`, `Cube` (`size`), `Sphere` (`radius`), `Cylinder` & `Capsule` (`radius`, `height`, `axis`), `Mesh` (`points`, `faceVertexCounts`, `faceVertexIndices`, `normals` with full `faceVarying` / `vertex` / `uniform` / `constant` interpolation preserved during polygon fan triangulation), `Scope`, and `PhysicsScene`.
- **Dynamic Transform Composition (`xformOpOrder`):** Composes `xformOp:translate`, `xformOp:orient` (`quatf`/`quatd` in USD `(w, x, y, z)` order), `xformOp:rotateXYZ`/`X`/`Y`/`Z`, `xformOp:scale`, and `matrix4d xformOp:transform` (OpenUSD row-vector convention decomposed to canonical TRS) in exact authored order.
- **Materials & Shaders (`UsdShade`):** Full OpenUSD/Isaac Sim boilerplate:
  - `prepend apiSchemas = ["MaterialBindingAPI", ...]` on bound prims
  - `rel material:binding = </World/Materials/...>`
  - `token outputs:surface.connect = </World/Materials/.../PreviewSurface.outputs:surface>`
  - `uniform token info:id = "UsdPreviewSurface"` with `diffuseColor`, `roughness`, `metallic`, `ior`, `opacity`, and `emissiveColor`.
- **Physics Schemas (`UsdPhysics`):**
  - Body/collider prims author `PhysicsRigidBodyAPI`, `PhysicsMassAPI`, and `PhysicsCollisionAPI` (`physics:rigidBodyEnabled`, `physics:kinematicEnabled`, `physics:collisionEnabled`, `physics:mass`).
  - Surface properties (`physics:staticFriction`, `physics:dynamicFriction`, `physics:restitution`) are authored on `Material` prims carrying `PhysicsMaterialAPI` and linked via `rel material:binding:physics = </World/Materials/...>`.

### Flattened-Stage Scope & Multi-Layer USD Flattener
`rt_usd` targets **flattened ASCII `#usda 1.0` stages**:
- Binary `.usdc` (`PXR-USDC`) files are rejected cleanly with actionable guidance.
- Unsupported composition arcs (`references`, `payload`, `subLayers`, `variantSets`, `over`) emit explicit warnings surfaced in both the console log and the **Stage** panel warning tooltip.
- To flatten complex multi-layer or binary USD assets from Omniverse / Isaac Sim, run the included helper (requires `pip install usd-core`):
  ```bash
  python3 scripts/flatten_usd_stage.py input_asset.usdc flattened_stage.usda
  ```

---

## 2. Canonical `FrameTransform` (Z-Up ↔ Y-Up Interop)

External robotics simulators (**MuJoCo**, **NVIDIA Isaac Sim**) default to **Right-Handed Z-up** with **`(w, x, y, z)`** quaternions, whereas `RealityTransformer` uses **Right-Handed Y-up**, SI meters, and canonical **`(x, y, z, w)`** (`w >= 0`). `rt::usd::FrameTransform` enforces exact equivalence across every coordinate conversion:

| Quantity | Z-Up → Y-Up Conversion | Guarantee |
| :--- | :--- | :--- |
| **Position / Velocity** | $(x, y, z)_Z \mapsto (x, z, -y)_Y \cdot \text{metersPerUnit}$ | Right-handed basis rotation $R_{Z\to Y} = R_x(-90^\circ)$ |
| **Scale / Half-Extents** | $(s_x, s_y, s_z)_Z \mapsto (\|s_x\|, \|s_z\|, \|s_y\|)_Y$ | Strictly permutes positive magnitudes (never flips winding) |
| **Orientation (Quaternion)** | $q_Y = q_{Z\to Y} \cdot q_Z \cdot \overline{q_{Z\to Y}}$ | Similarity transform (conjugation) matching converted local geometry |
| **Storage Order** | `(w, x, y, z)` ↔ `(x, y, z, w)` with $w \ge 0$ | Eliminates quaternion double-cover flips |

![Z-Up OpenUSD Robotics Stage — Compute Path-Traced in RealityTransformer Studio](images/v101_zup_pathtraced.png)

*`zup_robotics_test.usda` (`upAxis = "Z"`, `WedgeRamp` with `faceVarying` normals, off-axis rotated `TargetCube`, upright `axis = "Z"` `RobotBase`, emissive `EndEffector`) loaded directly into RealityTransformer's Compute Path Tracer with automatic Z-up → Y-up conversion.*

---

## 3. Clean C++/Python State Bridge

### A. In-Process `nanobind` API (`rt_wm._rt_core`)
Load, inspect, convert, and save `.usda` stages directly from Python:

```python
from rt_wm import _rt_core

stage = _rt_core.load_usda("build/bin/stages/zup_robotics_test.usda")
cube = stage.find_prim("/World/TargetCube")
phys_mat = stage.resolve_physics_material(cube)
pos_y = _rt_core.FrameTransform.pos_z_to_y(cube.translate, stage.meters_per_unit)
_rt_core.save_usda(stage, "exported_stage.usda")
```

### B. Live External-Solver UDP Streaming (`python/rt_wm/usd/`)
A zero-dependency Python client streams prim poses and optional holographic World-Model Ghost overlays (`~1–4 KB/frame`) to Studio's non-blocking `StateBridgeServer` (default `127.0.0.1:5555`, configurable via `--bridge-host` / `--bridge-port`, enforcing a strict `65,000`-byte UDP datagram size guard):

```python
from rt_wm.usd import StateBridgeClient, PrimState, GhostState

with StateBridgeClient("127.0.0.1", 5555, source_name="MuJoCo", z_up=True, quat_wxyz=True) as bridge:
    bridge.send_frame(
        step_index=step,
        sim_time_sec=step / 60.0,
        prims={"/World/TargetCube": PrimState(pos=xpos, quat=xquat_wxyz, scale=(0.40, 0.25, 0.45))},
        ghosts={"/World/TargetCube": GhostState(pred_pos=pred_pos, pred_quat=pred_quat, epistemic_std=0.22)},
    )
```

Helper adapters `build_mujoco_prim_states(...)` and `build_isaac_prim_states(...)` map raw `mjData.xpos`/`xquat` or Isaac Sim tensor outputs directly into USD prim pose dictionaries.

### Quick Live Demo
```powershell
# Terminal 1: Launch Studio with zup_robotics_test.usda + UDP State Bridge listening
.\run.ps1 studio-stage

# Terminal 2: Stream live 60 Hz Z-up poses + uncertainty-tinted Ghost overlay from Python
.\run.ps1 demo-bridge
```

*(For Windows ↔ WSL2 cross-network streaming, pass `--bridge-host 0.0.0.0` to Studio and `--host <wsl-ip>` to the Python script.)*

---

## 4. Verification & Optional Official Pixar `pxr` Compliance
- **C++ Unit Suite (`RT_UsdCoreTests`):** Verifies asymmetric, non-uniformly scaled, off-axis Z-up → Y-up vertex equivalence (`< 1e-4`), `MaterialBindingAPI` + `PhysicsMaterialAPI` + `UsdPreviewSurface` + `matrix4d` round-trip, `faceVarying` normals, composition-arc warnings, binary `.usdc` error handling, UDP loopback round-trip, and `> 65 KB` datagram rejection.
- **Python `pytest` (`python/tests/test_usd_stage_bridge.py`):** Verifies `_rt_core` `.usda` bindings, Python `StateBridgeClient` → C++ `StateBridgeServer` wire parity, and includes an optional `pytest.importorskip("pxr")` test that validates exported `rover_arena.usda` and `zup_robotics_test.usda` directly against Pixar's official `pxr.Usd.Stage.Open` runtime whenever `usd-core` is installed.
