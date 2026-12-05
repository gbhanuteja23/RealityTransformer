# RealityTransformer Studio — UI, Docking, Stage Inspector & WSLg Guide (`v1.0.1`)

**RealityTransformer Studio** is a native C++20 / OpenGL 4.6 + Dear ImGui Docking workstation engineered for live World Model inspection, real-time PBR & Compute Path Tracing, and OpenUSD (`.usda`) Stage authoring.

![RealityTransformer Studio — Compute Path-Traced Cornell Box with Live OpenUSD Stage Panel](images/studio_v101_cornell_stage.jpg)

*Live Compute Path-Traced Cornell Box (`1160 Accumulated Samples`, `8940 Triangles`, `BVH Depth 19`) running alongside the docked **Stage** hierarchy (`/World/Floor`, `Ceiling`, `BackWall`, `LeftWall`, `RightWall`, `CeilingLight`), **Render Controls**, **Telemetry**, and the `v1.0.1` branded Studio header bar.*

---

## 1. Branded Studio Header Bar & Application Icon

- **Custom Brand Emblem & App Icon:** The RealityTransformer logo represents a solid metallic 3D isometric cube (deterministic physics) phase-shifting across a diagonal path-traced light beam into a cyan → indigo → magenta holographic wireframe twin (probabilistic World-Model Ghost).
  - Multi-size RGBA icons (`256 / 64 / 32 px`) are applied via `glfwSetWindowIcon` for the window titlebar and taskbar, and `cpp/rt_renderer/resources/app_icon.rc` embeds `realitytransformer.ico` into native Windows MSVC `.exe` builds.
- **Top Header Bar:** Displays `File`, `Stage`, and `Layout` menus on the left, a centered obsidian-glass **`RealityTransformer STUDIO`** brand pill above a cyan → indigo → magenta spectral accent rule, and the active engine stack tag (`v1.0.1 | OpenUSD | OpenGL 4.6 | Jolt + ONNX`) on the right.

---

## 2. Default Docking Layout & Persistent HiDPI Settings (`studio_layout.ini`)

Every Studio panel is docked cleanly on first launch via `ImGui::DockBuilder` while retaining 100% of Dear ImGui's native resizing, floating, tabbing, and re-docking freedom:

| Dock Region | Panel(s) | Role |
| :--- | :--- | :--- |
| **Left (`20%`)** | `World Model Studio` | Play/Pause/Step/Reset, Stage 2 Hi-Fi toggle, Ghost overlay & re-anchor horizon, drift/epistemic/ONNX CPU telemetry |
| **Center Top (`58% × 68%`)** | `Viewport` *(Central Node)* | Live 3D RasterPBR / Compute Path-Traced / AOV Viewport with WASD + RMB look + scroll zoom |
| **Center Bottom (`58% × 32%`)** | `Render Controls` | Render Mode switcher, Max Bounces, Samples/Frame, RR/NEE/Oren-Nayar toggles, A-Trous Denoiser controls |
| **Right Top (`22% × 62%`)** | `Material Editor` + `Stage` *(Tabbed)* | Real-time PBR material sliders + live OpenUSD `/World/...` prim hierarchy & Property Inspector |
| **Right Bottom (`22% × 38%`)** | `Telemetry` | FPS, frame time (ms), accumulated samples, triangle count, BVH depth & rebuilds |

### Persistent HiDPI Font & Layout Across Builds
- Bundles scalable TrueType **`Roboto-Medium.ttf`** rasterized dynamically via Dear ImGui `v1.93` at **`22 px`** default (with live **Layout → Font Size** slider & `16 / 18 / 22 / 26 / 32 px` presets).
- A native `[RealityTransformer][Settings]` `ImGuiSettingsHandler` persists `FontSize` and `SoftwareCursor` alongside your custom window docking inside `build/bin/studio_layout.ini`.
- CMake's `POST_BUILD` script (`cpp/rt_renderer/cmake/StageStudioOutput.cmake`) automatically stages rebuilt binaries, fonts, icons, and `.usda` sample stages into `build/bin/` (or `build/bin/win64/` on Windows) **without overwriting your customized `studio_layout.ini`**.
- Snap back to factory defaults anytime via **Layout → Reset Default Layout** or `--reset-layout`.

---

## 3. Unified OpenUSD **Stage** Panel & Toolbar Workflow

![RealityTransformer Studio — Stage Toolbar Menu & Sample Stages](images/studio_v101_stage_menu.jpg)

### Toolbar `Stage` Menu
- **Open Stage (`.usda`)...** — Opens the built-in cross-platform Dear ImGui File Browser modal (with `Stages`, `Examples`, `Project Root`, and `.. (Up)` bookmarks plus editable path bar; requires zero OS dialog dependencies like `zenity`).
- **Save / Export Viewport as `.usda`...** — Syncs the latest Viewport transforms and Material Editor edits back into `#usda 1.0` and exports a spec-compliant file.
- **Create Stage from Viewport** — Re-captures all currently visible Viewport entities and materials into a fresh `/World/...` USD stage.
- **New Empty Stage** — Resets to a clean `/World` root stage.
- **Built-in Sample Stages** — Instant 1-click switching between `Rover Arena (Y-up .usda)`, `Z-Up Robotics Test (Z-up .usda)`, `Live Jolt + ONNX World Model`, and `Cornell Box (Path Traced)`.
- **Python State Bridge (`UDP 127.0.0.1:5555`)** — Toggle the live external solver UDP receiver on or off.

### **Stage** Panel Features
- **Live Hierarchy & Visibility:** Displays every visible prim under `/World/...` with per-prim visibility checkboxes, colored `UsdGeom` type chips (`[Xform]`, `[Cube]`, `[Sphere]`, `[Cylinder]`, `[Mesh]`), and `UsdPhysics` badges (`[RB]`, `[Kin]`, `[Col]`).
- **Explicit Pose-Ownership Gating:** While live Jolt simulation or an active Python UDP State Bridge owns prim transforms, the Inspector displays an unmistakable **"Driven by Jolt Simulation"** or **"Driven by Python State Bridge"** banner and disables (`BeginDisabled`) the Transform sliders so manual edits never fight live physics. Pause simulation or disconnect the bridge to edit `Translate`, `Rotate (deg)`, and `Scale` interactively.
- **UsdPhysics & Material Jump:** Displays `RigidBody` / `Collider` / `Mass` and resolved `PhysicsMaterialAPI` friction & restitution, plus an **Edit in Material Editor** button that focuses `Material Editor` and selects the prim's bound material.

---

## 4. WSLg / Linux Engineering Fixes Included
- **Zero Phantom Wayland Shadow Box:** `scripts/run.sh` launches interactive WSLg Studio over XWayland/X11 (`env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11`) while preserving `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` RTX GPU acceleration, eliminating WSLg Weston's frozen `libdecor-cairo` `1280×720` drop shadow on maximize.
- **Always-Visible Cursor on WSLg:** Automatically enables Dear ImGui's crisp GPU-rendered cursor (`io.MouseDrawCursor = true`, toggleable via **Layout → Software Cursor (WSLg)**) when running inside WSL2 where Linux Xcursor themes are absent.
- **Smooth Viewport Camera Controls:** In WSLg, right-click camera look avoids XWayland's broken `GLFW_CURSOR_DISABLED` pointer-warp / `XI_RawMotion` spikes and computes smooth 1:1 pixel deltas directly (`0.06` deg/px default sensitivity with per-frame spike clamping).
