"""Scene & PathTracer Suite — Feature F7: Dirty-Flag Perspective Camera (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import signal

from harness.e2e_api import E2ETestCase, TestContext, TestResult, TestStatus
from harness.process_runner import run_engine_cli, run_engine_xvfb


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_camera_case(ctx: TestContext, case_id: str, needs_gl: bool = False) -> TestResult:
    exe = ctx.require_cpp_target("scene_contract_test")
    if needs_gl:
        res = run_engine_xvfb(exe, ["--case", case_id], cwd=ctx.repo_root, timeout_s=30.0, gl_backend=ctx.gl_backend)
    else:
        res = run_engine_cli(exe, ["--case", case_id], cwd=ctx.repo_root, timeout_s=30.0)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out after 30s")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-400:]}",
        )
    return TestResult(TestStatus.PASS, f"{case_id} passed via scene_contract_test")


def _run_f7_t1_01(ctx: TestContext) -> TestResult:
    return _run_camera_case(ctx, "F7_T1_01", needs_gl=False)


def _run_f7_t1_02(ctx: TestContext) -> TestResult:
    return _run_camera_case(ctx, "F7_T1_02", needs_gl=False)


def _run_f7_t1_03(ctx: TestContext) -> TestResult:
    return _run_camera_case(ctx, "F7_T1_03", needs_gl=True)


def _run_f7_t1_04(ctx: TestContext) -> TestResult:
    return _run_camera_case(ctx, "F7_T1_04", needs_gl=True)


def _run_f7_t1_05(ctx: TestContext) -> TestResult:
    return _run_camera_case(ctx, "F7_T1_05", needs_gl=False)


def _run_f7_t2_01(ctx: TestContext) -> TestResult:
    return _run_camera_case(ctx, "F7_T2_01", needs_gl=False)


def _run_f7_t2_02(ctx: TestContext) -> TestResult:
    return _run_camera_case(ctx, "F7_T2_02", needs_gl=True)


def _run_f7_t2_03(ctx: TestContext) -> TestResult:
    return _run_camera_case(ctx, "F7_T2_03", needs_gl=False)


def _run_f7_t2_04(ctx: TestContext) -> TestResult:
    return _run_camera_case(ctx, "F7_T2_04", needs_gl=True)


def _run_f7_t2_05(ctx: TestContext) -> TestResult:
    return _run_camera_case(ctx, "F7_T2_05", needs_gl=True)


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F7_T1_01", "Camera view/proj/invView/invProj inverses and LookAt forward alignment", "F7", 1, "scene_pathtracer", "Verify view*invView==I, proj*invProj==I, and LookAt alignment", _run_f7_t1_01),
        E2ETestCase("F7_T1_02", "Camera dirty-flag lifecycle and setter invalidation", "F7", 1, "scene_pathtracer", "Verify ConsumeDirtyFlag and Position/YawPitch/FOV/NearFar dirty marking", _run_f7_t1_02),
        E2ETestCase("F7_T1_03", "Synthetic Input WASD+QE fly movement updates position and dirty flag", "F7", 1, "scene_pathtracer", "Verify Camera::UpdateFromInput moves along Forward/Right/WorldUp", _run_f7_t1_03),
        E2ETestCase("F7_T1_04", "Right-click mouse look captures cursor, updates yaw/pitch, and marks dirty", "F7", 1, "scene_pathtracer", "Verify RMB mouse-look capture, delta application, and release", _run_f7_t1_04),
        E2ETestCase("F7_T1_05", "SetViewportSize updates aspect ratio/projection and ignores identical size", "F7", 1, "scene_pathtracer", "Verify SetViewportSize dirty behavior and 16:9 aspect update", _run_f7_t1_05),
        E2ETestCase("F7_T2_01", "Zero viewport dimensions ignored safely without NaN/Inf projection", "F7", 2, "scene_pathtracer", "Verify SetViewportSize(0,0), (0,720), (1280,0) safety", _run_f7_t2_01),
        E2ETestCase("F7_T2_02", "Pitch clamped strictly to [-89, 89] degrees under extreme setter/mouse look", "F7", 2, "scene_pathtracer", "Verify pitch clamp prevents gimbal flip and NaN Right vector", _run_f7_t2_02),
        E2ETestCase("F7_T2_03", "FOV [15, 110] and Near/Far boundary clamping maintain finite projection", "F7", 2, "scene_pathtracer", "Verify FOV and near/far clamping produce finite invertible projection", _run_f7_t2_03),
        E2ETestCase("F7_T2_04", "Degenerate LookAt(p, p), dt=0, and unfocused viewport behave safely", "F7", 2, "scene_pathtracer", "Verify coincident LookAt, zero dt, and unfocused input safety", _run_f7_t2_04),
        E2ETestCase("F7_T2_05", "Scroll splits FOV zoom (dirty) vs RMB speed adjustment (non-dirty)", "F7", 2, "scene_pathtracer", "Verify scroll zooms FOV when free and tunes clamped moveSpeed during RMB fly", _run_f7_t2_05),
    ]
