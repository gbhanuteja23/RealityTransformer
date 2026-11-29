"""Foundation Suite — Feature F11: std430/std140 GPU Struct Layout Verification (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import signal

from harness.e2e_api import E2ETestCase, TestContext, TestResult, TestStatus
from harness.process_runner import run_engine_xvfb


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_layout_cpp_case(ctx: TestContext, case_id: str) -> TestResult:
    exe = ctx.require_cpp_target("foundation_layout_test")
    res = run_engine_xvfb(exe, ["--case", case_id], cwd=ctx.repo_root, timeout_s=30.0, gl_backend=ctx.gl_backend)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-500:]}",
        )
    return TestResult(TestStatus.PASS, f"{case_id} passed via foundation_layout_test")


def _run_f11_t1_01(ctx: TestContext) -> TestResult:
    res = _run_layout_cpp_case(ctx, "F11_T1_01")
    if res.status != TestStatus.PASS:
        return res
    if ctx.binary_path is not None and ctx.binary_path.is_file():
        cli_res = run_engine_xvfb(
            ctx.binary_path,
            ["--verify-only"],
            cwd=ctx.repo_root,
            timeout_s=30.0,
            gl_backend=ctx.gl_backend,
        )
        if cli_res.timed_out or _is_crash(cli_res) or cli_res.returncode != 0:
            return TestResult(
                TestStatus.FAIL,
                f"RealityTransformer --verify-only failed during F11_T1_01: {(cli_res.stderr or cli_res.stdout)[-400:]}",
            )
    return res


def _run_f11_t1_02(ctx: TestContext) -> TestResult:
    return _run_layout_cpp_case(ctx, "F11_T1_02")


def _run_f11_t1_03(ctx: TestContext) -> TestResult:
    return _run_layout_cpp_case(ctx, "F11_T1_03")


def _run_f11_t1_04(ctx: TestContext) -> TestResult:
    return _run_layout_cpp_case(ctx, "F11_T1_04")


def _run_f11_t1_05(ctx: TestContext) -> TestResult:
    return _run_layout_cpp_case(ctx, "F11_T1_05")


def _run_f11_t2_01(ctx: TestContext) -> TestResult:
    return _run_layout_cpp_case(ctx, "F11_T2_01")


def _run_f11_t2_02(ctx: TestContext) -> TestResult:
    return _run_layout_cpp_case(ctx, "F11_T2_02")


def _run_f11_t2_03(ctx: TestContext) -> TestResult:
    return _run_layout_cpp_case(ctx, "F11_T2_03")


def _run_f11_t2_04(ctx: TestContext) -> TestResult:
    return _run_layout_cpp_case(ctx, "F11_T2_04")


def _run_f11_t2_05(ctx: TestContext) -> TestResult:
    return _run_layout_cpp_case(ctx, "F11_T2_05")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F11_T1_01", "GPULayoutVerifier passes all SSBO and UBO layout checks", "F11", 1, "foundation", "Verify GPULayoutVerifier validates all 4 SSBOs and 4 UBOs", _run_f11_t1_01),
        E2ETestCase("F11_T1_02", "BVHNodeGPU (32B) and TriangleGPU (112B) std430 stride/offsets match", "F11", 1, "foundation", "Verify BVHNodeGPU & TriangleGPU GL_TOP_LEVEL_ARRAY_STRIDE and GL_OFFSET", _run_f11_t1_02),
        E2ETestCase("F11_T1_03", "MaterialGPU (64B) and LightGPU (64B) std430 stride/offsets match", "F11", 1, "foundation", "Verify MaterialGPU & LightGPU GL_TOP_LEVEL_ARRAY_STRIDE and GL_OFFSET", _run_f11_t1_03),
        E2ETestCase("F11_T1_04", "CameraUBO (288B), PathTracerParamsUBO (80B), DenoiserParamsUBO (32B), RasterObjectUBO (144B) std140 match", "F11", 1, "foundation", "Verify all 4 std140 UBO sizes and member offsets", _run_f11_t1_04),
        E2ETestCase("F11_T1_05", "SSBO GPU round-trip readback preserves packed float and uint bit-patterns", "F11", 1, "foundation", "Verify GPU compute SSBO readback bit-fidelity including floatBitsToUint", _run_f11_t1_05),
        E2ETestCase("F11_T2_01", "Regression detection: misaligned std430 SSBO layout fails verifier", "F11", 2, "foundation", "Verify misaligned SSBO layout is rejected by verifier", _run_f11_t2_01),
        E2ETestCase("F11_T2_02", "Regression detection: std140 UBO size/offset mismatch fails verifier", "F11", 2, "foundation", "Verify mismatched UBO layout is rejected by verifier", _run_f11_t2_02),
        E2ETestCase("F11_T2_03", "Multi-element SSBO array indexing (element [3]) matches C++ stride", "F11", 2, "foundation", "Verify element [3] stride across 4-element SSBO arrays", _run_f11_t2_03),
        E2ETestCase("F11_T2_04", "Sparse/optimized-out shader block check does not crash or false-pass", "F11", 2, "foundation", "Verify inactive/optimized-out SSBO/UBO member handling", _run_f11_t2_04),
        E2ETestCase("F11_T2_05", "Invalid/zero GL program handle rejected cleanly without crash", "F11", 2, "foundation", "Verify invalid GL program handle 0/999999 fails cleanly", _run_f11_t2_05),
    ]
