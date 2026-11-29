"""Foundation Suite — Feature F4: Core Platform Subsystem (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import os
import signal

from harness.e2e_api import E2ETestCase, PendingTargetError, TestContext, TestResult, TestStatus
from harness.process_runner import run_command, run_engine_xvfb, run_interactive_sigterm


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_core_cpp_case(ctx: TestContext, case_id: str) -> TestResult:
    exe = ctx.require_cpp_target("foundation_core_test")
    res = run_engine_xvfb(exe, ["--case", case_id], cwd=ctx.repo_root, timeout_s=30.0, gl_backend=ctx.gl_backend)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out after 30s")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-400:]}",
        )
    return TestResult(TestStatus.PASS, f"{case_id} passed via foundation_core_test")


def _run_f4_t1_01(ctx: TestContext) -> TestResult:
    binary = ctx.require_binary()
    res = run_engine_xvfb(binary, ["--verify-only"], cwd=ctx.repo_root, timeout_s=30.0, gl_backend=ctx.gl_backend)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, "RealityTransformer --verify-only timed out")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"RealityTransformer --verify-only crashed (sig={res.terminated_by_signal})")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"RealityTransformer --verify-only exited {res.returncode}: {(res.stderr or res.stdout).strip()[-400:]}",
        )
    if not (res.stdout + res.stderr).strip():
        return TestResult(TestStatus.FAIL, "RealityTransformer --verify-only produced empty startup output")
    return TestResult(TestStatus.PASS, "RealityTransformer --verify-only launched and exited 0 under Xvfb")


def _run_f4_t1_02(ctx: TestContext) -> TestResult:
    return _run_core_cpp_case(ctx, "F4_T1_02")


def _run_f4_t1_03(ctx: TestContext) -> TestResult:
    return _run_core_cpp_case(ctx, "F4_T1_03")


def _run_f4_t1_04(ctx: TestContext) -> TestResult:
    exe = ctx.require_cpp_target("foundation_core_test")
    res = run_engine_xvfb(exe, ["--case", "F4_T1_04"], cwd=ctx.repo_root, timeout_s=30.0, gl_backend=ctx.gl_backend)
    if res.timed_out or _is_crash(res) or res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"F4_T1_04 failed (rc={res.returncode}, sig={res.terminated_by_signal}): {(res.stderr or res.stdout)[-400:]}",
        )
    combined = res.stdout + "\n" + res.stderr
    for marker in ("INFO", "WARN", "ERROR"):
        if marker not in combined.upper():
            return TestResult(TestStatus.FAIL, f"Logger output missing {marker} level marker")
    return TestResult(TestStatus.PASS, "Logger INFO/WARN/ERROR and GL KHR_debug diagnostics verified")


def _run_f4_t1_05(ctx: TestContext) -> TestResult:
    return _run_core_cpp_case(ctx, "F4_T1_05")


def _run_f4_t2_01(ctx: TestContext) -> TestResult:
    binary = ctx.require_binary()
    res = run_engine_xvfb(
        binary,
        ["--definitely-invalid-flag-xyz"],
        cwd=ctx.repo_root,
        timeout_s=20.0,
        gl_backend=ctx.gl_backend,
    )
    if res.timed_out:
        return TestResult(TestStatus.FAIL, "Unknown CLI flag caused hang/timeout")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"Unknown CLI flag caused crash signal {res.terminated_by_signal}")
    if res.returncode == 0:
        return TestResult(TestStatus.FAIL, "Unknown CLI flag unexpectedly exited 0")
    if not (res.stdout + res.stderr).strip():
        return TestResult(TestStatus.FAIL, "Unknown CLI flag exited non-zero without error/usage message")
    return TestResult(TestStatus.PASS, f"Unknown CLI flag rejected cleanly with exit code {res.returncode}")


def _run_f4_t2_02(ctx: TestContext) -> TestResult:
    binary = ctx.require_binary()
    bad_invocations = [
        (["--frames", "-5"], "negative --frames"),
        (["--scene", "__missing_scene_999__"], "nonexistent --scene"),
        (["--screenshot"], "missing --screenshot value"),
    ]
    for args, label in bad_invocations:
        res = run_engine_xvfb(binary, args, cwd=ctx.repo_root, timeout_s=20.0, gl_backend=ctx.gl_backend)
        if res.timed_out:
            return TestResult(TestStatus.FAIL, f"{label} timed out")
        if _is_crash(res):
            return TestResult(TestStatus.FAIL, f"{label} crashed with signal {res.terminated_by_signal}")
        if res.returncode == 0:
            return TestResult(TestStatus.FAIL, f"{label} unexpectedly exited 0")
        if not (res.stdout + res.stderr).strip():
            return TestResult(TestStatus.FAIL, f"{label} produced empty error message")
    return TestResult(TestStatus.PASS, "All invalid CLI option values exited non-zero cleanly with diagnostics")


def _run_f4_t2_03(ctx: TestContext) -> TestResult:
    exe = None
    args: list[str] = []
    try:
        exe = ctx.require_cpp_target("foundation_core_test")
        args = ["--case", "F4_T2_03"]
    except PendingTargetError:
        exe = ctx.require_binary()
        args = ["--verify-only"]

    env = dict(os.environ)
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    env.pop("WAYLAND_SOCKET", None)
    env.pop("XDG_RUNTIME_DIR", None)
    res = run_command([str(exe), *args], cwd=ctx.repo_root, env=env, timeout_s=20.0)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, "Missing DISPLAY check timed out")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"Missing DISPLAY triggered crash signal {res.terminated_by_signal}")
    if res.returncode == 0:
        return TestResult(TestStatus.FAIL, "Expected Window init without DISPLAY/Wayland to fail cleanly (returned 0)")
    return TestResult(TestStatus.PASS, f"Unset DISPLAY/Wayland handled gracefully without crash (rc={res.returncode})")


def _run_f4_t2_04(ctx: TestContext) -> TestResult:
    return _run_core_cpp_case(ctx, "F4_T2_04")


def _run_f4_t2_05(ctx: TestContext) -> TestResult:
    binary = ctx.require_binary()
    res = run_interactive_sigterm(
        binary,
        [],
        wait_before_term_s=1.5,
        term_timeout_s=5.0,
        cwd=ctx.repo_root,
        use_xvfb=True,
        gl_backend=ctx.gl_backend,
    )
    if res.timed_out:
        return TestResult(TestStatus.FAIL, "Process did not exit within 5s of SIGTERM")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"SIGTERM shutdown triggered crash signal {res.terminated_by_signal}")
    return TestResult(TestStatus.PASS, f"Interactive process terminated cleanly on SIGTERM (rc={res.returncode})")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F4_T1_01", "RealityTransformer binary launches cleanly in --verify-only / Xvfb mode", "F4", 1, "foundation", "Verify binary launches and passes --verify-only under Xvfb", _run_f4_t1_01),
        E2ETestCase("F4_T1_02", "OpenGL 4.6 Core Profile context creation succeeds", "F4", 1, "foundation", "Verify GL 4.6 Core context creation via reality_core::Window", _run_f4_t1_02),
        E2ETestCase("F4_T1_03", "Window lifecycle create, poll, swap, close, destroy succeeds cleanly", "F4", 1, "foundation", "Verify Window lifecycle and clean teardown", _run_f4_t1_03),
        E2ETestCase("F4_T1_04", "Logger and GL KHR_debug startup diagnostics emit cleanly", "F4", 1, "foundation", "Verify Logger levels and GL KHR_debug output", _run_f4_t1_04),
        E2ETestCase("F4_T1_05", "Timer monotonic delta and Input state API work cleanly", "F4", 1, "foundation", "Verify Timer elapsed/delta and Input query API", _run_f4_t1_05),
        E2ETestCase("F4_T2_01", "Unknown CLI flag exits non-zero gracefully without crash", "F4", 2, "foundation", "Verify unknown CLI flag returns non-zero without crash", _run_f4_t2_01),
        E2ETestCase("F4_T2_02", "Invalid CLI option values fail gracefully with descriptive error", "F4", 2, "foundation", "Verify invalid --frames/--scene/--screenshot args fail cleanly", _run_f4_t2_02),
        E2ETestCase("F4_T2_03", "Unset DISPLAY/Wayland failure handled gracefully without segfault", "F4", 2, "foundation", "Verify missing display failure does not segfault", _run_f4_t2_03),
        E2ETestCase("F4_T2_04", "Window resize callback updates dimensions and handles 0x0 safely", "F4", 2, "foundation", "Verify resize callback and 0x0 minimized window safety", _run_f4_t2_04),
        E2ETestCase("F4_T2_05", "Clean shutdown on SIGTERM without segfault or leaked processes", "F4", 2, "foundation", "Verify clean SIGTERM shutdown under Xvfb", _run_f4_t2_05),
    ]
