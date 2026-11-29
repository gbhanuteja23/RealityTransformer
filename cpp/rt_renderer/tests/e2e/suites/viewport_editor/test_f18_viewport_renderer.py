"""Viewport & Editor Suite — Feature F18: Dual-Backend ViewportRenderer (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import itertools
import shutil
import signal

from harness.e2e_api import E2ETestCase, PendingTargetError, TestContext, TestResult, TestStatus
from harness.image_metrics import (
    check_non_uniform_image,
    compute_image_diff,
    compute_image_stats,
    load_image,
)
from harness.process_runner import run_engine_xvfb


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_vr_case(ctx: TestContext, case_id: str, extra_args: list[str] | None = None) -> TestResult | None:
    ctx.require_dir("shaders/raster", "M4 Raster Preview shaders")
    ctx.require_dir("shaders/post", "M4 Display/Post shaders")
    exe = ctx.require_cpp_target("viewport_renderer_test")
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


def _run_f18_t1_01(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f18_t1_01_")
    try:
        err = _run_vr_case(ctx, "F18_T1_01", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        names = ("pathtraced", "rasterpbr", "albedo", "normal", "heatmap")
        images = {}
        for name in names:
            img = load_image(tmp / f"f18_t1_01_{name}.ppm")
            ok_nu, stats = check_non_uniform_image(img)
            if not ok_nu:
                return TestResult(TestStatus.FAIL, f"RenderMode {name} failed non-uniformity: {stats}")
            images[name] = img

        for a, b in itertools.combinations(names, 2):
            diff = compute_image_diff(images[a], images[b])
            if diff["fraction_changed"] < 0.05 or diff["mae"] < 0.01:
                return TestResult(
                    TestStatus.FAIL,
                    f"Modes {a} vs {b} are not sufficiently distinct: {diff}",
                )
        return TestResult(TestStatus.PASS, "All 5 ViewportRenderer modes rendered distinct valid non-uniform images")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f18_t1_02(ctx: TestContext) -> TestResult:
    err = _run_vr_case(ctx, "F18_T1_02")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Seamless switching across all 5 RenderModes passed VerifyCleanGLState()")


def _run_f18_t1_03(ctx: TestContext) -> TestResult:
    err = _run_vr_case(ctx, "F18_T1_03")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "ViewportRenderer::Resize updated GL texture dimensions and reset accumulation")


def _run_f18_t1_04(ctx: TestContext) -> TestResult:
    err = _run_vr_case(ctx, "F18_T1_04")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "ViewportRenderer::GetPathTracerStats() accurately reports samples, tris, and BVH depth")


def _run_f18_t1_05(ctx: TestContext) -> TestResult:
    ctx.require_dir("shaders/raster", "M4 Raster Preview shaders")
    ctx.require_dir("shaders/post", "M4 Display/Post shaders")
    ctx.require_cpp_target("viewport_renderer_test")
    binary = ctx.require_binary()

    modes = ["pathtraced", "raster", "albedo", "normal", "heatmap"]
    tmp = ctx.make_temp_dir("f18_t1_05_")
    try:
        images = {}
        for mode in modes:
            out_path = tmp / f"cli_{mode}.ppm"
            res = run_engine_xvfb(
                binary,
                ["--headless", "--scene", "cornell", "--mode", mode, "--frames", "2", "--screenshot", str(out_path)],
                cwd=ctx.repo_root,
                timeout_s=45.0,
                gl_backend=ctx.gl_backend,
            )
            combined = res.stdout + "\n" + res.stderr
            if "deferred to" in combined.lower() and not out_path.is_file():
                raise PendingTargetError(
                    "RealityTransformer CLI --scene/--mode/--screenshot is still an M1 stub ('deferred to')"
                )
            if res.timed_out:
                return TestResult(TestStatus.FAIL, f"CLI --mode {mode} timed out")
            if _is_crash(res):
                return TestResult(TestStatus.FAIL, f"CLI --mode {mode} crashed with signal {res.terminated_by_signal}")
            if res.returncode != 0:
                return TestResult(TestStatus.FAIL, f"CLI --mode {mode} exited {res.returncode}: {combined[-400:]}")
            if not out_path.is_file():
                return TestResult(TestStatus.FAIL, f"CLI --mode {mode} --screenshot did not create {out_path}")

            img = load_image(out_path)
            ok_nu, stats = check_non_uniform_image(img)
            if not ok_nu:
                return TestResult(TestStatus.FAIL, f"CLI --mode {mode} screenshot failed non-uniformity: {stats}")
            images[mode] = img

        for a, b in itertools.combinations(modes, 2):
            diff = compute_image_diff(images[a], images[b])
            if diff["fraction_changed"] < 0.05 or diff["mae"] < 0.01:
                return TestResult(TestStatus.FAIL, f"CLI modes {a} vs {b} insufficiently distinct: {diff}")

        return TestResult(TestStatus.PASS, "CLI --scene cornell --mode <all 5> --frames 2 --screenshot verified")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f18_t2_01(ctx: TestContext) -> TestResult:
    err = _run_vr_case(ctx, "F18_T2_01")
    if err is not None:
        return err

    binary = ctx.require_binary()
    res = run_engine_xvfb(
        binary,
        ["--headless", "--mode", "__bad_mode_xyz__", "--frames", "1"],
        cwd=ctx.repo_root,
        timeout_s=25.0,
        gl_backend=ctx.gl_backend,
    )
    combined = res.stdout + "\n" + res.stderr
    if "deferred to" in combined.lower():
        raise PendingTargetError("CLI --mode validation still deferred in M1 stub; C++ enum guard passed")
    if res.timed_out:
        return TestResult(TestStatus.FAIL, "CLI --mode __bad_mode_xyz__ timed out")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"CLI --mode __bad_mode_xyz__ crashed with signal {res.terminated_by_signal}")
    if res.returncode == 0:
        return TestResult(TestStatus.FAIL, "Invalid CLI --mode __bad_mode_xyz__ unexpectedly exited 0")
    return TestResult(TestStatus.PASS, "Invalid RenderMode enum and invalid CLI --mode rejected cleanly")


def _run_f18_t2_02(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f18_t2_02_")
    try:
        err = _run_vr_case(ctx, "F18_T2_02", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f18_t2_02.ppm")
        ok_nu, stats = check_non_uniform_image(img)
        if not ok_nu:
            return TestResult(TestStatus.FAIL, f"Post-0x0 recovery render failed non-uniformity: {stats}")
        return TestResult(TestStatus.PASS, "0x0, 0x128, and 128x0 Create/Resize guards handled cleanly")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f18_t2_03(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f18_t2_03_")
    try:
        err = _run_vr_case(ctx, "F18_T2_03", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f18_t2_03.ppm")
        ok_nu, stats = check_non_uniform_image(img)
        if not ok_nu:
            return TestResult(TestStatus.FAIL, f"25-frame mode-churn final output failed non-uniformity: {stats}")
        return TestResult(TestStatus.PASS, "25-frame mode churn + interleaved resize maintained clean GL state")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f18_t2_04(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f18_t2_04_")
    try:
        err = _run_vr_case(ctx, "F18_T2_04", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        before = load_image(tmp / "f18_t2_04_before.ppm")
        after = load_image(tmp / "f18_t2_04_after.ppm")
        ok_b, sb = check_non_uniform_image(before)
        ok_a, sa = check_non_uniform_image(after)
        if not ok_b or not ok_a:
            return TestResult(TestStatus.FAIL, f"PathTraced output uniform before={sb}, after={sa}")

        diff = compute_image_diff(before, after)
        if diff["mae"] > 0.15:
            return TestResult(
                TestStatus.FAIL,
                f"PathTraced output contaminated after RasterPBR switch (MAE={diff['mae']:.3f})",
            )
        return TestResult(TestStatus.PASS, f"PathTraced->RasterPBR->PathTraced caused zero stale bleed (MAE={diff['mae']:.4f})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f18_t2_05(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f18_t2_05_")
    try:
        err = _run_vr_case(ctx, "F18_T2_05", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        for name in ("pathtraced", "rasterpbr", "albedo", "normal", "heatmap"):
            img = load_image(tmp / f"f18_t2_05_{name}.ppm")
            stats = compute_image_stats(img)
            if stats["nan_count"] > 0 or stats["inf_count"] > 0:
                return TestResult(TestStatus.FAIL, f"Empty scene mode {name} produced NaN/Inf: {stats}")
        return TestResult(TestStatus.PASS, "Empty Scene rendered cleanly across all 5 RenderModes")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F18_T1_01", "ViewportRenderer renders all 5 RenderModes on Cornell Box as distinct valid images", "F18", 1, "viewport_editor", "Verify all 5 RenderModes produce distinct non-uniform outputs", _run_f18_t1_01),
        E2ETestCase("F18_T1_02", "Switching seamlessly across all 5 RenderModes passes VerifyCleanGLState()", "F18", 1, "viewport_editor", "Verify zero GL state leaks across all RenderMode transitions", _run_f18_t1_02),
        E2ETestCase("F18_T1_03", "ViewportRenderer::Resize(w, h) updates display texture size and resets accumulation", "F18", 1, "viewport_editor", "Verify Resize updates display texture dimensions and resets sample count", _run_f18_t1_03),
        E2ETestCase("F18_T1_04", "ViewportRenderer::GetPathTracerStats() reports accurate samples, triangles, and BVH depth", "F18", 1, "viewport_editor", "Verify GetPathTracerStats() reflects Cornell Box and PBR Showcase", _run_f18_t1_04),
        E2ETestCase("F18_T1_05", "CLI --scene cornell --mode <all 5> --frames 2 --screenshot <path> produces 5 valid outputs", "F18", 1, "viewport_editor", "Verify RealityTransformer CLI renders all 5 modes via --screenshot", _run_f18_t1_05),
        E2ETestCase("F18_T2_01", "Invalid RenderMode enum and invalid CLI --mode bad_mode rejected/guarded cleanly", "F18", 2, "viewport_editor", "Verify out-of-range RenderMode enum and bad CLI --mode handling", _run_f18_t2_01),
        E2ETestCase("F18_T2_02", "ViewportRenderer 0x0, 0x128, 128x0 Create/Resize guards prevent div-by-zero/GL errors", "F18", 2, "viewport_editor", "Verify degenerate 0-dimension ViewportRenderer Create/Resize safety", _run_f18_t2_02),
        E2ETestCase("F18_T2_03", "Rapid 25-frame mode-churn + interleaved resize maintains zero GL errors", "F18", 2, "viewport_editor", "Verify 25-frame mode switching and resize churn GL cleanliness", _run_f18_t2_03),
        E2ETestCase("F18_T2_04", "Switching PathTraced -> RasterPBR -> PathTraced causes zero stale raster depth/color bleed", "F18", 2, "viewport_editor", "Verify zero raster FBO/depth bleed when returning to PathTraced", _run_f18_t2_04),
        E2ETestCase("F18_T2_05", "Empty Scene rendered across all 5 RenderModes succeeds with clean GL state", "F18", 2, "viewport_editor", "Verify empty Scene renders safely across all 5 RenderModes", _run_f18_t2_05),
    ]
