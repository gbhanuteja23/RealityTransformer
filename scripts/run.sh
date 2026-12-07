#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${REPO_ROOT}/build/bin"
EXAMPLES_DIR="${BIN_DIR}/examples"
VENV_PY="${REPO_ROOT}/.venv/bin/python"

export LD_LIBRARY_PATH="${BIN_DIR}:${REPO_ROOT}/third_party/onnxruntime/lib:${LD_LIBRARY_PATH:-}"
export MESA_GL_VERSION_OVERRIDE="${MESA_GL_VERSION_OVERRIDE:-4.6}"
export MESA_GLSL_VERSION_OVERRIDE="${MESA_GLSL_VERSION_OVERRIDE:-460}"

CMD="${1:-help}"
shift || true

ensure_binaries() {
    if [[ ! -x "${BIN_DIR}/RealityTransformer" ]]; then
        echo "[RealityTransformer] Prebuilt binaries not found in build/bin/. Building linux-wsl-renderer..."
        cmake --preset linux-wsl-renderer
        cmake --build --preset linux-wsl-renderer
        mkdir -p "${EXAMPLES_DIR}"
        cp "${REPO_ROOT}/build/linux-wsl-renderer/cpp/rt_renderer/RealityTransformer" "${BIN_DIR}/"
        cp "${REPO_ROOT}/build/linux-wsl-renderer/cpp/rt_sim_core/bench_throughput" "${BIN_DIR}/"
        cp "${REPO_ROOT}/build/linux-wsl-renderer/cpp/rt_inference/rt_infer_verify" "${BIN_DIR}/"
        cp "${REPO_ROOT}/third_party/onnxruntime/lib/"libonnxruntime* "${BIN_DIR}/"
        if [[ ! -f "${BIN_DIR}/studio_layout.ini" && -f "${REPO_ROOT}/cpp/rt_renderer/src/editor/studio_layout.ini" ]]; then
            cp "${REPO_ROOT}/cpp/rt_renderer/src/editor/studio_layout.ini" "${BIN_DIR}/studio_layout.ini"
        fi
        if [[ -f "${REPO_ROOT}/cpp/rt_renderer/assets/fonts/Roboto-Medium.ttf" ]]; then
            mkdir -p "${BIN_DIR}/fonts"
            cp "${REPO_ROOT}/cpp/rt_renderer/assets/fonts/Roboto-Medium.ttf" "${BIN_DIR}/fonts/"
        fi
        if [[ -d "${REPO_ROOT}/cpp/rt_renderer/assets/icons" ]]; then
            mkdir -p "${BIN_DIR}/icons"
            cp "${REPO_ROOT}/cpp/rt_renderer/assets/icons/"*.png "${REPO_ROOT}/cpp/rt_renderer/assets/icons/"*.ico "${BIN_DIR}/icons/" 2>/dev/null || true
        fi
        if [[ -d "${REPO_ROOT}/cpp/rt_renderer/assets/stages" ]]; then
            mkdir -p "${BIN_DIR}/stages"
            cp "${REPO_ROOT}/cpp/rt_renderer/assets/stages/"*.usda "${BIN_DIR}/stages/" 2>/dev/null || true
        fi
    fi
}

sync_examples() {
    mkdir -p "${EXAMPLES_DIR}"
    [[ -f "${REPO_ROOT}/runs/v1_report/rover_hifi_wm.onnx" ]] && cp "${REPO_ROOT}/runs/v1_report/rover_hifi_wm.onnx" "${EXAMPLES_DIR}/"
    [[ -f "${REPO_ROOT}/runs/v1_report/parity_fixture.bin" ]] && cp "${REPO_ROOT}/runs/v1_report/parity_fixture.bin" "${EXAMPLES_DIR}/"
    [[ -f "${REPO_ROOT}/runs/v1_report/rover_pusher3d/ghost_trajectory_hifi.json" ]] && cp "${REPO_ROOT}/runs/v1_report/rover_pusher3d/ghost_trajectory_hifi.json" "${EXAMPLES_DIR}/"
    [[ -f "${REPO_ROOT}/runs/v1_report/cartpole3d/cartpole3d_nominal_wm.onnx" ]] && cp "${REPO_ROOT}/runs/v1_report/cartpole3d/cartpole3d_nominal_wm.onnx" "${EXAMPLES_DIR}/"
    [[ -f "${REPO_ROOT}/runs/v1_report/cartpole3d/nominal_parity_fixture.bin" ]] && cp "${REPO_ROOT}/runs/v1_report/cartpole3d/nominal_parity_fixture.bin" "${EXAMPLES_DIR}/"
}

run_headless_gl() {
    env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=1 \
        MESA_GL_VERSION_OVERRIDE=4.6 MESA_GLSL_VERSION_OVERRIDE=460 \
        xvfb-run -a -s "-screen 0 1280x720x24" "$@"
}

run_interactive_gl() {
    # Force XWayland/X11 under WSLg to avoid Weston's stale 1280x720 Wayland CSD shadow
    # artifact when maximizing GLFW windows, while keeping NVIDIA D3D12 hardware acceleration.
    env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 \
        MESA_D3D12_DEFAULT_ADAPTER_NAME="${MESA_D3D12_DEFAULT_ADAPTER_NAME:-NVIDIA}" \
        "$@"
}

case "${CMD}" in
    studio)
        ensure_binaries
        echo "[Studio] Launching Live Jolt High-Fidelity + C++ ONNX Ghost World Model..."
        run_interactive_gl "${BIN_DIR}/RealityTransformer" \
            --scene worldmodel_live \
            --onnx "${EXAMPLES_DIR}/rover_hifi_wm.onnx" \
            --regime hifi \
            --mode raster \
            "$@"
        ;;

    studio-tejas)
        ensure_binaries
        echo "[Studio] Launching HAL Tejas 6-DOF Airbase Takeoff/Landing + C++ ONNX Pilot & World Model..."
        run_interactive_gl "${BIN_DIR}/RealityTransformer" \
            --scene hal_tejas_live \
            --onnx "${EXAMPLES_DIR}/hal_tejas_hifi_wm.onnx" \
            --pilot "${EXAMPLES_DIR}/hal_tejas_pilot.onnx" \
            --regime hifi \
            --mode raster \
            "$@"
        ;;

    studio-replay)
        ensure_binaries
        echo "[Studio] Launching Offline Compute Path-Traced Replay (ghost_trajectory_hifi.json)..."
        run_interactive_gl "${BIN_DIR}/RealityTransformer" \
            --scene worldmodel_replay \
            --replay "${EXAMPLES_DIR}/ghost_trajectory_hifi.json" \
            --mode pathtraced \
            --samples 2 \
            "$@"
        ;;

    studio-cornell)
        ensure_binaries
        run_interactive_gl "${BIN_DIR}/RealityTransformer" \
            --scene cornell \
            --mode pathtraced \
            --samples 2 \
            "$@"
        ;;

    studio-showcase)
        ensure_binaries
        run_interactive_gl "${BIN_DIR}/RealityTransformer" \
            --scene pbr_showcase \
            --mode pathtraced \
            --samples 2 \
            "$@"
        ;;

    studio-stage)
        ensure_binaries
        STAGE_FILE="${BIN_DIR}/stages/zup_robotics_test.usda"
        echo "[Studio] Launching OpenUSD Stage (${STAGE_FILE}) + Python State Bridge (UDP :5555)..."
        run_interactive_gl "${BIN_DIR}/RealityTransformer" \
            --stage "${STAGE_FILE}" \
            --mode raster \
            "$@"
        ;;

    demo-bridge)
        echo "[Bridge] Streaming live Z-up Python poses -> RealityTransformer Studio..."
        "${VENV_PY}" "${REPO_ROOT}/scripts/demo_python_state_bridge.py" "$@"
        ;;

    render-showcase)
        ensure_binaries
        OUT_PPM="${1:-${EXAMPLES_DIR}/showcase_pathtraced.ppm}"
        echo "[Render] Headless Compute Path-Traced RoverPusher3D + Ghost Overlay -> ${OUT_PPM}"
        run_headless_gl "${BIN_DIR}/RealityTransformer" \
            --headless \
            --scene worldmodel_replay \
            --replay "${EXAMPLES_DIR}/ghost_trajectory_hifi.json" \
            --mode pathtraced \
            --width 640 --height 360 --samples 4 --frames 6 \
            --screenshot "${OUT_PPM}"
        echo "[Render] Saved: ${OUT_PPM}"
        ;;

    train-tejas)
        echo "[Train] Training HAL Tejas 6-DOF SAC Pilot + Stage 1/2 World Models on CUDA..."
        MPLCONFIGDIR=/tmp/rt_mpl "${VENV_PY}" -u -m rt_wm.cli.train_hal_tejas \
            --device cuda --out "${REPO_ROOT}/runs/hal_tejas" "$@"
        echo "[Train] Staged HAL Tejas ONNX pilot & World Models into build/bin/examples/."
        ;;

    train-worldmodel)
        echo "[Train] Running full Stage 1 (CartPole3D + RoverPusher3D) & Stage 2 Hi-Fi Residual pipeline on CUDA..."
        MPLCONFIGDIR=/tmp/rt_mpl "${VENV_PY}" -u -m rt_wm.cli.run_v1_pipeline \
            --device cuda --out "${REPO_ROOT}/runs/v1_report" "$@"
        sync_examples
        echo "[Train] Updated build/bin/examples/ with newly trained ONNX models & ghost trajectory."
        ;;

    train-cartpole)
        echo "[Train] Training Stage 1 CartPole3D SAC + Probabilistic World Model + MPPI..."
        MPLCONFIGDIR=/tmp/rt_mpl "${VENV_PY}" -u -m rt_wm.cli.collect_and_train_stage1 \
            --env cartpole3d --device cuda --out "${REPO_ROOT}/runs/v1_report" "$@"
        sync_examples
        ;;

    train-rover)
        echo "[Train] Training Stage 1 Nominal + Stage 2 Hi-Fi Residual World Model on RoverPusher3D..."
        MPLCONFIGDIR=/tmp/rt_mpl "${VENV_PY}" -u -m rt_wm.cli.collect_and_train_stage1 \
            --env rover_pusher3d --device cuda --out "${REPO_ROOT}/runs/v1_report"
        MPLCONFIGDIR=/tmp/rt_mpl "${VENV_PY}" -u -m rt_wm.cli.adapt_stage2_hifi \
            --env rover_pusher3d --device cuda --out "${REPO_ROOT}/runs/v1_report" "$@"
        sync_examples
        ;;

    verify)
        ensure_binaries
        echo "=== 1. Headless Parallel Jolt Throughput Benchmark ==="
        "${BIN_DIR}/bench_throughput" --envs 32 --steps 1000 --threads 16
        echo ""
        echo "=== 2. C++ ONNX Runtime Parity & CPU Latency (RoverPusher3D Stage 2 Hi-Fi) ==="
        "${BIN_DIR}/rt_infer_verify" \
            --model "${EXAMPLES_DIR}/rover_hifi_wm.onnx" \
            --fixture "${EXAMPLES_DIR}/parity_fixture.bin" \
            --iters 1000
        echo ""
        echo "=== 3. C++ ONNX Runtime Parity & CPU Latency (CartPole3D Stage 1 Nominal) ==="
        "${BIN_DIR}/rt_infer_verify" \
            --model "${EXAMPLES_DIR}/cartpole3d_nominal_wm.onnx" \
            --fixture "${EXAMPLES_DIR}/nominal_parity_fixture.bin" \
            --iters 1000
        ;;

    help|*)
        cat <<'EOF'
RealityTransformer Launcher (scripts/run.sh / run.ps1)

Commands:
  studio            Launch interactive OpenGL 4.6 Studio (Live Jolt Hi-Fi + C++ ONNX Ghost)
  studio-tejas      Launch HAL Tejas 6-DOF Fighter Jet Takeoff/Landing + ONNX Pilot & Ghost
  studio-replay     Launch interactive Studio scrubbing ghost_trajectory_hifi.json (PathTraced)
  studio-cornell    Launch interactive Cornell Box Compute Path Tracer
  studio-showcase   Launch interactive PBR Showcase Compute Path Tracer
  studio-stage      Launch OpenUSD (.usda) Stage + Python UDP State Bridge
  demo-bridge       Stream live Z-up Python poses into Studio over UDP :5555
  render-showcase   Render headless Compute Path-Traced PPM from build/bin/examples/
  train-tejas       Train HAL Tejas 6-DOF SAC Pilot + Stage 1/2 World Models on RTX 5060
  train-worldmodel  Train full Stage 1 + Stage 2 World Models on RTX 5060 & refresh build/bin/examples/
  train-cartpole    Train Stage 1 CartPole3D World Model on RTX 5060
  train-rover       Train Stage 1 + Stage 2 Hi-Fi Residual RoverPusher3D World Model on RTX 5060
  verify            Run prebuilt bench_throughput & rt_infer_verify from build/bin/
EOF
        ;;
esac
