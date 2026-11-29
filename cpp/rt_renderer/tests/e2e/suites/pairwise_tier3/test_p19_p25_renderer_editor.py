"""Pairwise Tier 3 Suite — M4/M5 Renderer & Editor Pairwise Tests (P19..P25)."""

from __future__ import annotations

import math
import signal

from harness.e2e_api import E2ETestCase, TestContext, TestResult, TestStatus
from harness.image_metrics import check_non_uniform_image, compute_image_diff, load_image
from harness.process_runner import run_engine_xvfb


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _pearson_corr(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n == 0 or len(b) != n:
        return 0.0
    ma = sum(a) / float(n)
    mb = sum(b) / float(n)
    num = 0.0
    da2 = 0.0
    db2 = 0.0
    for va, vb in zip(a, b):
        xa = va - ma
        xb = vb - mb
        num += xa * xb
        da2 += xa * xa
        db2 += xb * xb
    denom = math.sqrt(da2 * db2)
    return 0.0 if denom <= 1e-12 else (num / denom)


def _run_m4_case(ctx: TestContext, case_id: str, extra_args: list[str] | None = None) -> TestResult:
    exe = ctx.require_cpp_target("pairwise_m4_test")
    args = ["--case", case_id, *(extra_args or [])]
    res = run_engine_xvfb(exe, args, cwd=ctx.repo_root, timeout_s=90.0, gl_backend=ctx.gl_backend)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-400:]}",
        )
    return TestResult(TestStatus.PASS, f"{case_id} passed via pairwise_m4_test")


def _run_m5_case(ctx: TestContext, case_id: str) -> TestResult:
    exe = ctx.require_cpp_target("pairwise_m5_test")
    res = run_engine_xvfb(exe, ["--case", case_id], cwd=ctx.repo_root, timeout_s=90.0, gl_backend=ctx.gl_backend)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-400:]}",
        )
    return TestResult(TestStatus.PASS, f"{case_id} passed via pairwise_m5_test")


def _run_p19(ctx: TestContext) -> TestResult:
    out_dir = ctx.make_temp_dir("p19_")
    cpp_res = _run_m4_case(ctx, "P19", ["--out-dir", str(out_dir)])
    if cpp_res.status != TestStatus.PASS:
        return cpp_res
    disp_path = out_dir / "p19_display.ppm"
    if not disp_path.is_file():
        return TestResult(TestStatus.FAIL, "P19 missing p19_display.ppm output")
    img = load_image(disp_path)
    ok, stats = check_non_uniform_image(img)
    if not ok:
        return TestResult(TestStatus.FAIL, f"P19 display output failed non-uniformity: {stats}")
    return TestResult(TestStatus.PASS, "P19 HDR -> ATrous -> ACES/sRGB DisplayPass verified", details=stats)


def _run_p20(ctx: TestContext) -> TestResult:
    return _run_m4_case(ctx, "P20")


def _run_p21(ctx: TestContext) -> TestResult:
    out_dir = ctx.make_temp_dir("p21_")
    cpp_res = _run_m4_case(ctx, "P21", ["--out-dir", str(out_dir)])
    if cpp_res.status != TestStatus.PASS:
        return cpp_res
    pt_img = load_image(out_dir / "p21_pathtraced.ppm")
    rs_img = load_image(out_dir / "p21_raster.ppm")
    if (pt_img.width, pt_img.height) != (rs_img.width, rs_img.height):
        return TestResult(TestStatus.FAIL, "P21 RasterPBR and PathTraced dimensions differ")
    ok_pt, _ = check_non_uniform_image(pt_img)
    ok_rs, _ = check_non_uniform_image(rs_img)
    if not (ok_pt and ok_rs):
        return TestResult(TestStatus.FAIL, "P21 rendered uniform/invalid image")
    corr = _pearson_corr(pt_img.luma_grid(), rs_img.luma_grid())
    if corr < 0.25:
        return TestResult(TestStatus.FAIL, f"P21 RasterPBR vs PathTraced luma correlation too low: {corr:.3f}")
    return TestResult(TestStatus.PASS, f"P21 RasterPBR & PathTraced camera framing correlated (r={corr:.3f})")


def _run_p22(ctx: TestContext) -> TestResult:
    out_dir = ctx.make_temp_dir("p22_")
    cpp_res = _run_m4_case(ctx, "P22", ["--out-dir", str(out_dir)])
    if cpp_res.status != TestStatus.PASS:
        return cpp_res
    names = ("p22_pathtraced.ppm", "p22_raster.ppm", "p22_albedo.ppm", "p22_normal.ppm", "p22_heatmap.ppm")
    imgs = [load_image(out_dir / n) for n in names]
    for name, img in zip(names, imgs):
        ok, stats = check_non_uniform_image(img)
        if not ok:
            return TestResult(TestStatus.FAIL, f"P22 mode {name} failed non-uniformity: {stats}")
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            diff = compute_image_diff(imgs[i], imgs[j])
            if diff["fraction_changed"] < 0.05 or diff["mae"] < 0.01:
                return TestResult(
                    TestStatus.FAIL,
                    f"P22 modes {names[i]} and {names[j]} not sufficiently distinct: {diff}",
                )
    return TestResult(TestStatus.PASS, "P22 all 5 RenderModes rendered distinct valid Cornell Box outputs")


def _run_p23(ctx: TestContext) -> TestResult:
    return _run_m4_case(ctx, "P23")


def _run_p24(ctx: TestContext) -> TestResult:
    return _run_m5_case(ctx, "P24")


def _run_p25(ctx: TestContext) -> TestResult:
    return _run_m5_case(ctx, "P25")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase(
            "P19",
            "HDR -> ATrous -> ACES/sRGB DisplayPass outputs valid [0,255] LDR with zero GL errors",
            "F5",
            3,
            "pairwise_tier3",
            "Verify full HDR -> ATrous -> DisplayPass pipeline outputs non-uniform LDR with clean GL state",
            _run_p19,
            features=("F5", "F15", "F17"),
        ),
        E2ETestCase(
            "P20",
            "Toggling denoiser off during mode switches leaves zero stale FBO/texture state",
            "F15",
            3,
            "pairwise_tier3",
            "Verify toggling denoiser off across RasterPBR/PathTraced switches avoids stale textures and GL leaks",
            _run_p20,
            features=("F15", "F16"),
        ),
        E2ETestCase(
            "P21",
            "RasterPreviewPass + sky gradient + DisplayPass matches PathTraced camera framing",
            "F16",
            3,
            "pairwise_tier3",
            "Verify RasterPBR and PathTraced render matching camera framing on PBR Showcase",
            _run_p21,
            features=("F16", "F17"),
        ),
        E2ETestCase(
            "P22",
            "All 5 RenderModes render distinct valid images on Cornell Box",
            "F10",
            3,
            "pairwise_tier3",
            "Verify PathTraced, RasterPBR, AlbedoBuffer, NormalBuffer, and BVHHeatmap all produce distinct images",
            _run_p22,
            features=("F10", "F17", "F18"),
        ),
        E2ETestCase(
            "P23",
            "Rapidly toggling RasterPBR <-> PathTraced over 20 frames passes VerifyCleanGLState()",
            "F16",
            3,
            "pairwise_tier3",
            "Verify 20-frame rapid mode toggle between RasterPBR and PathTraced passes VerifyCleanGLState",
            _run_p23,
            features=("F16", "F18"),
        ),
        E2ETestCase(
            "P24",
            "ViewportRenderer resize + ViewportPanel resize resets accumulation and updates dimensions",
            "F18",
            3,
            "pairwise_tier3",
            "Verify ImGui ViewportPanel resize updates ViewportRenderer dimensions and resets accumulation",
            _run_p24,
            features=("F18", "F19"),
        ),
        E2ETestCase(
            "P25",
            "Live MaterialEditor / ControlsPanel mutations reset AccumulationBuffer immediately",
            "F14",
            3,
            "pairwise_tier3",
            "Verify live MaterialEditor and ControlsPanel edits reset AccumulationBuffer immediately",
            _run_p25,
            features=("F14", "F19"),
        ),
    ]
