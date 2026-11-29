"""Viewport & Editor Suite — Feature F19: Dear ImGui Docking Editor & Telemetry (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import shutil
import signal

from harness.e2e_api import E2ETestCase, PendingTargetError, TestContext, TestResult, TestStatus
from harness.image_metrics import check_non_uniform_image, load_image
from harness.process_runner import run_engine_xvfb


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_editor_case(ctx: TestContext, case_id: str, extra_args: list[str] | None = None) -> TestResult | None:
    ctx.require_dir("src/editor", "M5 Dear ImGui Editor subsystem")
    exe = ctx.require_cpp_target("viewport_editor_test")
    args = ["--case", case_id]
    if extra_args:
        args.extend(extra_args)
    res = run_engine_xvfb(exe, args, cwd=ctx.repo_root, timeout_s=60.0, gl_backend=ctx.gl_backend)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out after 60s")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-400:]}",
        )
    return None


def _run_f19_t1_01(ctx: TestContext) -> TestResult:
    err = _run_editor_case(ctx, "F19_T1_01")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "ImGuiLayer docking context and all editor panels initialized and shut down cleanly")


def _run_f19_t1_02(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f19_t1_02_")
    try:
        err = _run_editor_case(ctx, "F19_T1_02", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f19_t1_02.ppm")
        if img.width <= 640 or img.height <= 360:
            return TestResult(TestStatus.FAIL, f"Expected resized viewport > 640x360, got {img.width}x{img.height}")
        ok_nu, stats = check_non_uniform_image(img)
        if not ok_nu:
            return TestResult(TestStatus.FAIL, f"Resized viewport render failed non-uniformity: {stats}")
        return TestResult(TestStatus.PASS, f"ViewportPanel auto-resize updated renderer to {img.width}x{img.height} and reset accumulation")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f19_t1_03(ctx: TestContext) -> TestResult:
    err = _run_editor_case(ctx, "F19_T1_03")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "ControlsPanel settings (RenderMode, Bounces, SPF, RR, NEE, Denoiser) drive PathTracer")


def _run_f19_t1_04(ctx: TestContext) -> TestResult:
    err = _run_editor_case(ctx, "F19_T1_04")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "MaterialEditorPanel live edits reset accumulation immediately without BVH rebuild")


def _run_f19_t1_05(ctx: TestContext) -> TestResult:
    err = _run_editor_case(ctx, "F19_T1_05")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "TelemetryPanel HUD and Scene switcher update samples, triangles, and BVH depth")


def _run_f19_t2_01(ctx: TestContext) -> TestResult:
    err = _run_editor_case(ctx, "F19_T2_01")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Invalid/extreme UI inputs clamped safely with zero NaN/Inf or GL errors")


def _run_f19_t2_02(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f19_t2_02_")
    try:
        err = _run_editor_case(ctx, "F19_T2_02", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f19_t2_02.ppm")
        ok_nu, stats = check_non_uniform_image(img)
        if not ok_nu:
            return TestResult(TestStatus.FAIL, f"Expanded ViewportPanel render failed non-uniformity: {stats}")
        return TestResult(TestStatus.PASS, "Collapsed/minimized ViewportPanel guarded cleanly and recovered on expand")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f19_t2_03(ctx: TestContext) -> TestResult:
    err = _run_editor_case(ctx, "F19_T2_03")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "MaterialEditorPanel handled empty scene and out-of-bounds selection safely")


def _run_f19_t2_04(ctx: TestContext) -> TestResult:
    ctx.require_dir("src/editor", "M5 Dear ImGui Editor subsystem")
    ctx.require_cpp_target("viewport_editor_test")
    binary = ctx.require_binary()

    for args, label in (
        (["--frames", "10"], "windowed Xvfb --frames 10"),
        (["--headless", "--frames", "10"], "headless --frames 10"),
    ):
        res = run_engine_xvfb(binary, args, cwd=ctx.repo_root, timeout_s=45.0, gl_backend=ctx.gl_backend)
        combined = res.stdout + "\n" + res.stderr
        if "RealityTransformer (M1)" in combined or "deferred to" in combined.lower():
            raise PendingTargetError("RealityTransformer executable is still running M1 stub rather than M5 editor")
        if res.timed_out:
            return TestResult(TestStatus.FAIL, f"{label} timed out")
        if _is_crash(res):
            return TestResult(TestStatus.FAIL, f"{label} crashed with signal {res.terminated_by_signal}")
        if res.returncode != 0:
            return TestResult(TestStatus.FAIL, f"{label} exited {res.returncode}: {combined[-400:]}")

    # Edge validation: --frames 0 and --frames -1 must exit cleanly or reject without crashing or hanging
    for args, label in (
        (["--headless", "--frames", "0"], "headless --frames 0"),
        (["--headless", "--frames", "-1"], "headless --frames -1"),
    ):
        res = run_engine_xvfb(binary, args, cwd=ctx.repo_root, timeout_s=8.0, gl_backend=ctx.gl_backend)
        combined = res.stdout + "\n" + res.stderr
        if "RealityTransformer (M1)" in combined or "deferred to" in combined.lower():
            raise PendingTargetError("RealityTransformer executable is still running M1 stub rather than M5 editor")
        if res.timed_out:
            return TestResult(
                TestStatus.FAIL,
                f"{label} hung / timed out after 8s (expected clean exit or non-crash rejection)",
            )
        if _is_crash(res):
            return TestResult(TestStatus.FAIL, f"{label} crashed with signal {res.terminated_by_signal}")

    return TestResult(TestStatus.PASS, "Multi-frame Xvfb, headless, and --frames 0/-1 edge launches handled cleanly")


def _run_f19_t2_05(ctx: TestContext) -> TestResult:
    err = _run_editor_case(ctx, "F19_T2_05")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Rapid scene switching (Cornell/PBRShowcase/Empty) leaked zero GL state/errors")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F19_T1_01", "ImGuiLayer initializes docking context (ImGuiConfigFlags_DockingEnable) & all editor panels", "F19", 1, "viewport_editor", "Verify ImGui docking context and all 4 editor panels render and shutdown cleanly", _run_f19_t1_01),
        E2ETestCase("F19_T1_02", "ViewportPanel auto-resizing updates ViewportRenderer dimensions and resets accumulation", "F19", 1, "viewport_editor", "Verify ViewportPanel resize propagates to ViewportRenderer and resets samples", _run_f19_t1_02),
        E2ETestCase("F19_T1_03", "ControlsPanel controls (RenderMode, Bounces 1-16, SPF 1-8, RR, NEE, Denoiser) drive PathTracerSettings", "F19", 1, "viewport_editor", "Verify ControlsPanel controls mutate PathTracerSettings and accumulation behavior", _run_f19_t1_03),
        E2ETestCase("F19_T1_04", "MaterialEditorPanel live edit resets accumulation immediately without BVH rebuild", "F19", 1, "viewport_editor", "Verify MaterialEditorPanel live edit resets samples without rebuilding BVH", _run_f19_t1_04),
        E2ETestCase("F19_T1_05", "TelemetryPanel HUD & Scene switcher update FPS, frame time ms, samples, tris, BVH depth", "F19", 1, "viewport_editor", "Verify TelemetryPanel HUD and Scene switcher metrics", _run_f19_t1_05),
        E2ETestCase("F19_T2_01", "Invalid/extreme UI inputs (Bounces 0/999, SPF 0/64, negative roughness/IOR) clamped safely", "F19", 2, "viewport_editor", "Verify UI and PathTracerSettings clamp extreme/invalid inputs safely", _run_f19_t2_01),
        E2ETestCase("F19_T2_02", "Collapsed/minimized ViewportPanel (0x0 / negative content region) guarded cleanly", "F19", 2, "viewport_editor", "Verify collapsed ViewportPanel (0x0) causes no FBO errors and recovers on expand", _run_f19_t2_02),
        E2ETestCase("F19_T2_03", "MaterialEditorPanel handles empty scene (0 materials) and OOB selected index (-1, 999) safely", "F19", 2, "viewport_editor", "Verify MaterialEditorPanel empty scene and out-of-bounds index safety", _run_f19_t2_03),
        E2ETestCase("F19_T2_04", "Multi-frame Xvfb editor launch (RealityTransformer --frames 10, headless, & --frames 0/-1) shuts down cleanly", "F19", 2, "viewport_editor", "Verify multi-frame editor launch under Xvfb, headless mode, and --frames 0/-1 edge handling", _run_f19_t2_04),
        E2ETestCase("F19_T2_05", "Rapid scene switching (Cornell -> PBRShowcase -> Empty -> Cornell) leaks zero GL resources/errors", "F19", 2, "viewport_editor", "Verify rapid scene switching resets samples and leaves clean GL state", _run_f19_t2_05),
    ]
