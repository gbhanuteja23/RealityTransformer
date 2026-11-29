"""Scene & PathTracer Suite — Feature F14: Progressive RGBA32F Accumulation (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import signal
from pathlib import Path

from harness.e2e_api import E2ETestCase, TestContext, TestResult, TestStatus
from harness.image_metrics import check_convergence, compute_image_diff, load_image
from harness.process_runner import run_engine_xvfb


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_accum_case(ctx: TestContext, case_id: str) -> tuple[TestResult | None, Path]:
    exe = ctx.require_cpp_target("pathtracer_contract_test")
    ctx.require_file("shaders/pathtracer/pathtrace.comp", "M3 path tracer compute shader")
    ctx.require_file("shaders/pathtracer/atrous.comp", "M3 A-Trous denoiser compute shader")
    out_dir = ctx.make_temp_dir(f"{case_id.lower()}_")
    res = run_engine_xvfb(
        exe,
        ["--case", case_id, "--out-dir", str(out_dir)],
        cwd=ctx.repo_root,
        timeout_s=60.0,
        gl_backend=ctx.gl_backend,
    )
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out after 60s"), out_dir
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}"), out_dir
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-500:]}",
        ), out_dir
    return None, out_dir


def _run_f14_t1_01(ctx: TestContext) -> TestResult:
    err, out_dir = _run_accum_case(ctx, "F14_T1_01")
    if err is not None:
        return err
    low = load_image(out_dir / "low_spp.pfm")
    high = load_image(out_dir / "high_spp.pfm")
    ok, metrics = check_convergence(low, high)
    if not ok:
        return TestResult(TestStatus.FAIL, f"Convergence check (2 spp vs 48 spp) failed: {metrics}")
    return TestResult(
        TestStatus.PASS,
        f"Progressive 1/(N+1) convergence verified (noise_ratio={metrics['noise_reduction_ratio']:.2f}, drift={metrics['mean_drift']:.4f})",
    )


def _run_f14_t1_02(ctx: TestContext) -> TestResult:
    err, _ = _run_accum_case(ctx, "F14_T1_02")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Accumulation sample counter progression and delta decay verified")


def _run_f14_t1_03(ctx: TestContext) -> TestResult:
    err, out_dir = _run_accum_case(ctx, "F14_T1_03")
    if err is not None:
        return err
    before = load_image(out_dir / "before_cam.pfm")
    after = load_image(out_dir / "after_cam.pfm")
    diff = compute_image_diff(before, after)
    if diff["fraction_changed"] <= 0.10:
        return TestResult(TestStatus.FAIL, f"Camera mutation did not diverge output enough: {diff}")
    return TestResult(TestStatus.PASS, f"Camera mutation reset accumulation and diverged image (changed={diff['fraction_changed']:.2f})")


def _run_f14_t1_04(ctx: TestContext) -> TestResult:
    err, out_dir = _run_accum_case(ctx, "F14_T1_04")
    if err is not None:
        return err
    before = load_image(out_dir / "before_mat.pfm")
    after = load_image(out_dir / "after_mat.pfm")
    diff = compute_image_diff(before, after)
    if diff["mae"] <= 0.01 or diff["fraction_changed"] <= 0.10:
        return TestResult(TestStatus.FAIL, f"Material edit did not shift rendered output enough: {diff}")
    return TestResult(TestStatus.PASS, f"Material-only edit reset samples without BVH rebuild (mae={diff['mae']:.3f})")


def _run_f14_t1_05(ctx: TestContext) -> TestResult:
    err, _ = _run_accum_case(ctx, "F14_T1_05")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Settings change and Resize accumulation auto-reset verified")


def _run_f14_t2_01(ctx: TestContext) -> TestResult:
    err, out_dir = _run_accum_case(ctx, "F14_T2_01")
    if err is not None:
        return err
    low = load_image(out_dir / "low_spp.pfm")
    high = load_image(out_dir / "high_spp.pfm")
    ok_same, m_same = check_convergence(low, low)
    ok_rev, m_rev = check_convergence(high, low)
    if ok_same or ok_rev:
        return TestResult(
            TestStatus.FAIL,
            f"Negative convergence check unexpectedly passed: same={ok_same} ({m_same}), rev={ok_rev} ({m_rev})",
        )
    return TestResult(TestStatus.PASS, "Negative convergence sensitivity (same-image & reversed-order fail) verified")


def _run_f14_t2_02(ctx: TestContext) -> TestResult:
    err, _ = _run_accum_case(ctx, "F14_T2_02")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Entity transform mutation rebuilt BVH and reset accumulation")


def _run_f14_t2_03(ctx: TestContext) -> TestResult:
    err, _ = _run_accum_case(ctx, "F14_T2_03")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Resize(0,0) and same-dimension Resize no-ops preserved samples cleanly")


def _run_f14_t2_04(ctx: TestContext) -> TestResult:
    err, _ = _run_accum_case(ctx, "F14_T2_04")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "AccumulationBuffer::Create(0,0) nullopt and Reset() zeroing verified")


def _run_f14_t2_05(ctx: TestContext) -> TestResult:
    err, _ = _run_accum_case(ctx, "F14_T2_05")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Toggling enableDenoiser preserves accumulated samples without spurious reset")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F14_T1_01", "Progressive 1/(N+1) convergence (2 spp vs 48 spp) passes check_convergence", "F14", 1, "scene_pathtracer", "Verify noise drops monotonically with stable mean luma on Cornell Box", _run_f14_t1_01),
        E2ETestCase("F14_T1_02", "Sample counter advances linearly and frame delta decays over accumulation", "F14", 1, "scene_pathtracer", "Verify GetAccumulatedSamples 1..10 progression and SPF=4 reset", _run_f14_t1_02),
        E2ETestCase("F14_T1_03", "Camera mutation resets sampleCount to 0 and diverges rendered output", "F14", 1, "scene_pathtracer", "Verify camera dirty flag consumption resets accumulation cleanly", _run_f14_t1_03),
        E2ETestCase("F14_T1_04", "Material-only edit resets sampleCount without rebuilding BVH", "F14", 1, "scene_pathtracer", "Verify MarkMaterialsDirty resets samples while keeping BVHRebuildCount constant", _run_f14_t1_04),
        E2ETestCase("F14_T1_05", "Settings change and PathTracer::Resize reset accumulation and update dims", "F14", 1, "scene_pathtracer", "Verify maxBounces/enableNEE changes and Resize(96,64) auto-reset", _run_f14_t1_05),
        E2ETestCase("F14_T2_01", "Negative convergence check rejects identical (low,low) and reversed (high,low)", "F14", 2, "scene_pathtracer", "Verify check_convergence returns False on non-converging pairs", _run_f14_t2_01),
        E2ETestCase("F14_T2_02", "Geometry transform mutation increments BVHRebuildCount and resets samples", "F14", 2, "scene_pathtracer", "Verify entity transform translation rebuilds BVH and resets accumulation", _run_f14_t2_02),
        E2ETestCase("F14_T2_03", "Zero-dimension and same-dimension Resize preserve samples and GL state", "F14", 2, "scene_pathtracer", "Verify Resize(0,0) and no-op Resize(w,h) safety", _run_f14_t2_03),
        E2ETestCase("F14_T2_04", "AccumulationBuffer::Create(0,0) returns nullopt and Reset() zeroes RGBA32F", "F14", 2, "scene_pathtracer", "Verify AccumulationBuffer invalid dim rejection and zeroing Reset()", _run_f14_t2_04),
        E2ETestCase("F14_T2_05", "Toggling enableDenoiser preserves accumulated samples monotonically", "F14", 2, "scene_pathtracer", "Verify real-time denoiser toggle does not reset accumulation buffer", _run_f14_t2_05),
    ]
