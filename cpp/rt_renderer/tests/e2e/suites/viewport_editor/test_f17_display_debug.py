"""Viewport & Editor Suite — Feature F17: Final Display & Debug Pass (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import shutil
import signal

from harness.e2e_api import E2ETestCase, TestContext, TestResult, TestStatus
from harness.image_metrics import (
    ImageData,
    check_non_uniform_image,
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


def _sample_roi_rgb(img: ImageData, cx: int, cy: int, radius: int = 3) -> tuple[float, float, float]:
    sr = sg = sb = 0.0
    cnt = 0
    c = img.channels
    px = img.pixels
    for dy in range(-radius, radius + 1):
        y = max(0, min(img.height - 1, cy + dy))
        for dx in range(-radius, radius + 1):
            x = max(0, min(img.width - 1, cx + dx))
            base = (y * img.width + x) * c
            sr += px[base]
            sg += px[base + 1] if c >= 2 else px[base]
            sb += px[base + 2] if c >= 3 else px[base]
            cnt += 1
    inv = 1.0 / float(max(cnt, 1))
    return (sr * inv, sg * inv, sb * inv)


def _aces_filmic(x: float) -> float:
    num = x * (2.51 * x + 0.03)
    den = x * (2.43 * x + 0.59) + 0.14
    return max(0.0, min(1.0, num / den))


def _linear_to_srgb(c: float) -> float:
    c = max(0.0, min(1.0, c))
    if c <= 0.0031308:
        return c * 12.92
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def _run_display_case(ctx: TestContext, case_id: str, extra_args: list[str] | None = None) -> TestResult | None:
    ctx.require_dir("shaders/post", "M4 Display/Post shaders")
    exe = ctx.require_cpp_target("viewport_renderer_test")
    args = ["--case", case_id]
    if extra_args:
        args.extend(extra_args)
    res = run_engine_xvfb(exe, args, cwd=ctx.repo_root, timeout_s=45.0, gl_backend=ctx.gl_backend)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out after 45s")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-400:]}",
        )
    return None


def _run_f17_t1_01(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f17_t1_01_")
    try:
        err = _run_display_case(ctx, "F17_T1_01", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f17_t1_01.ppm")
        bands = []
        for idx in range(5):
            r, g, b = _sample_roi_rgb(img, idx * 32 + 16, img.height // 2, radius=4)
            bands.append((r + g + b) / 3.0)

        for i in range(4):
            if not (bands[i] < bands[i + 1]):
                return TestResult(TestStatus.FAIL, f"HDR ramp not strictly monotonic: {[round(v, 4) for v in bands]}")
        if bands[2] >= (250.0 / 255.0):
            return TestResult(TestStatus.FAIL, f"HDR input 1.0 saturated prematurely: {bands[2]:.4f}")
        if bands[4] > 1.0:
            return TestResult(TestStatus.FAIL, f"HDR highlight exceeded [0,1]: {bands[4]:.4f}")
        return TestResult(TestStatus.PASS, f"ACES Filmic HDR ramp monotonic and bounded: {[round(v, 3) for v in bands]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f17_t1_02(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f17_t1_02_")
    try:
        err = _run_display_case(ctx, "F17_T1_02", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f17_t1_02.ppm")
        r, g, b = _sample_roi_rgb(img, img.width // 2, img.height // 2, radius=4)
        mean_val = (r + g + b) / 3.0
        lsb_val = mean_val * 255.0
        expected_aces_srgb = _linear_to_srgb(_aces_filmic(0.214)) * 255.0
        if lsb_val <= 100.0:
            return TestResult(TestStatus.FAIL, f"Expected sRGB-lifted mid-gray (>100 LSB vs linear 55), got {lsb_val:.1f}")
        if abs(lsb_val - expected_aces_srgb) > 8.0:
            return TestResult(
                TestStatus.FAIL,
                f"sRGB output {lsb_val:.1f} LSB outside +-8 LSB of analytical ACES+sRGB {expected_aces_srgb:.1f}",
            )
        return TestResult(TestStatus.PASS, f"Linear->ACES->sRGB mid-gray accurate: {lsb_val:.1f} LSB (expected {expected_aces_srgb:.1f})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f17_t1_03(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f17_t1_03_")
    try:
        err = _run_display_case(ctx, "F17_T1_03", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f17_t1_03.ppm")
        ok_nu, stats = check_non_uniform_image(img)
        if not ok_nu:
            return TestResult(TestStatus.FAIL, f"AlbedoBuffer image failed non-uniformity: {stats}")

        lr, lg, lb = _sample_roi_rgb(img, 20, 64, radius=4)
        rr, rg, rb = _sample_roi_rgb(img, 108, 64, radius=4)
        if not (lr > 2.0 * lg and lr > 2.0 * lb):
            return TestResult(TestStatus.FAIL, f"AlbedoBuffer left wall ROI expected red, got ({lr:.3f},{lg:.3f},{lb:.3f})")
        if not (rg > 2.0 * rr and rg > 2.0 * rb):
            return TestResult(TestStatus.FAIL, f"AlbedoBuffer right wall ROI expected green, got ({rr:.3f},{rg:.3f},{rb:.3f})")
        return TestResult(TestStatus.PASS, "AlbedoBuffer debug mode accurately outputs Cornell Box wall albedos")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f17_t1_04(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f17_t1_04_")
    try:
        err = _run_display_case(ctx, "F17_T1_04", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f17_t1_04.ppm")
        ok_nu, stats = check_non_uniform_image(img)
        if not ok_nu:
            return TestResult(TestStatus.FAIL, f"NormalBuffer failed non-uniformity: {stats}")

        # Floor (+Y -> G dominant), Back wall (+Z -> B dominant), Left wall (+X -> R dominant), Right wall (-X -> R low, G/B ~0.5)
        fr, fg, fb = _sample_roi_rgb(img, 64, 114, radius=3)
        br, bg, bb = _sample_roi_rgb(img, 64, 64, radius=3)
        lr, lg, lb = _sample_roi_rgb(img, 10, 64, radius=3)
        rr, rg, rb = _sample_roi_rgb(img, 118, 64, radius=3)

        if not (fg > fr + 0.25 and fg > fb + 0.25):
            return TestResult(TestStatus.FAIL, f"Floor normal (+Y) expected G dominance, got ({fr:.2f},{fg:.2f},{fb:.2f})")
        if not (bb > br + 0.25 and bb > bg + 0.25):
            return TestResult(TestStatus.FAIL, f"Back wall normal (+Z) expected B dominance, got ({br:.2f},{bg:.2f},{bb:.2f})")
        if not (lr > lg + 0.25 and lr > lb + 0.25):
            return TestResult(TestStatus.FAIL, f"Left wall normal (+X) expected R dominance, got ({lr:.2f},{lg:.2f},{lb:.2f})")
        if not (rg > rr + 0.25 and rb > rr + 0.25):
            return TestResult(TestStatus.FAIL, f"Right wall normal (-X) expected low R vs G/B, got ({rr:.2f},{rg:.2f},{rb:.2f})")
        return TestResult(TestStatus.PASS, "NormalBuffer maps +/-X/+Y/+Z world normals into [0,1] RGB accurately")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f17_t1_05(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f17_t1_05_")
    try:
        err = _run_display_case(ctx, "F17_T1_05", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f17_t1_05.ppm")
        ok_nu, stats = check_non_uniform_image(img)
        if not ok_nu:
            return TestResult(TestStatus.FAIL, f"BVHHeatmap failed non-uniformity: {stats}")

        cr, cg, cb = _sample_roi_rgb(img, img.width // 2, img.height // 2, radius=10)
        tl_r, tl_g, tl_b = _sample_roi_rgb(img, 8, 8, radius=4)
        center_luma = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb
        corner_luma = 0.2126 * tl_r + 0.7152 * tl_g + 0.0722 * tl_b
        if not (center_luma > corner_luma or cr > tl_r):
            return TestResult(
                TestStatus.FAIL,
                f"Expected dense mesh center traversal intensity > corner sky: center=({cr:.3f},{cg:.3f},{cb:.3f}) vs corner=({tl_r:.3f},{tl_g:.3f},{tl_b:.3f})",
            )
        return TestResult(TestStatus.PASS, "BVHHeatmap visualizes spatially varying traversal cost cleanly")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f17_t2_01(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f17_t2_01_")
    try:
        err = _run_display_case(ctx, "F17_T2_01", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f17_t2_01.ppm")
        stats = compute_image_stats(img)
        if stats["nan_count"] > 0 or stats["inf_count"] > 0:
            return TestResult(TestStatus.FAIL, f"DisplayPass leaked NaN/Inf: {stats}")

        # Bottom-right quadrant had (-5.0, -1.0, 0.5) -> R/G clamped to 0, B > 0
        nr, ng, nb = _sample_roi_rgb(img, 48, 48, radius=4)
        if nr > 0.02 or ng > 0.02 or nb < 0.20:
            return TestResult(TestStatus.FAIL, f"Negative RGB quadrant not sanitized cleanly: ({nr:.3f},{ng:.3f},{nb:.3f})")

        # Top-left quadrant had NaN -> must not leak bright white garbage
        nan_r, nan_g, nan_b = _sample_roi_rgb(img, 16, 16, radius=4)
        if nan_r > 0.05 or nan_g > 0.05 or nan_b > 0.05:
            return TestResult(TestStatus.FAIL, f"NaN quadrant leaked non-zero output: ({nan_r:.3f},{nan_g:.3f},{nan_b:.3f})")
        return TestResult(TestStatus.PASS, "HDR NaN/+Inf/-Inf/negative values sanitized safely by DisplayPass")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f17_t2_02(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f17_t2_02_")
    try:
        err = _run_display_case(ctx, "F17_T2_02", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f17_t2_02.ppm")
        bands = []
        for idx in range(4):
            r, g, b = _sample_roi_rgb(img, idx * 32 + 16, img.height // 2, radius=4)
            bands.append((r + g + b) / 3.0)
        for i in range(3):
            if bands[i] > bands[i + 1] + 1e-4:
                return TestResult(TestStatus.FAIL, f"Extreme luminance ordering inverted: {bands}")
        if bands[3] <= bands[1]:
            return TestResult(TestStatus.FAIL, f"Expected 1e4 > 1e-6 output, got {bands}")
        return TestResult(TestStatus.PASS, f"Extreme luminance inputs remain bounded and monotonic: {[round(v, 3) for v in bands]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f17_t2_03(ctx: TestContext) -> TestResult:
    err = _run_display_case(ctx, "F17_T2_03")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Invalid input Texture2D and 0x0 target handled safely with clean GL state")


def _run_f17_t2_04(ctx: TestContext) -> TestResult:
    ctx.require_file("shaders/post/fullscreen.vert", "M4 fullscreen.vert")
    ctx.require_file("shaders/post/display_tonemap.frag", "M4 display_tonemap.frag")
    shaders_dir = ctx.require_dir("shaders", "Repository shaders directory")
    err = _run_display_case(ctx, "F17_T2_04", ["--shaders-dir", str(shaders_dir)])
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "shaders/post/{fullscreen.vert,display_tonemap.frag} compile and leave clean GL state")


def _run_f17_t2_05(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f17_t2_05_")
    try:
        err = _run_display_case(ctx, "F17_T2_05", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f17_t2_05.ppm")
        ok_nu, stats = check_non_uniform_image(img)
        if not ok_nu:
            return TestResult(TestStatus.FAIL, f"Out-of-range DisplayMode fallback produced invalid image: {stats}")
        return TestResult(TestStatus.PASS, "Out-of-range DisplayMode enum safely fell back with clean GL state")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F17_T1_01", "ACES Filmic tone mapping compresses HDR highlights (> 1.0) smoothly into [0, 1] sRGB", "F17", 1, "viewport_editor", "Verify ACES Filmic monotonic HDR highlight compression into [0,1] sRGB", _run_f17_t1_01),
        E2ETestCase("F17_T1_02", "Linear-to-sRGB gamma correction (LinearToSRGB) maps linear mid-gray accurately", "F17", 1, "viewport_editor", "Verify LinearToSRGB gamma lift within analytical tolerance", _run_f17_t1_02),
        E2ETestCase("F17_T1_03", "AlbedoBuffer debug mode outputs base material diffuse albedo cleanly", "F17", 1, "viewport_editor", "Verify AlbedoBuffer debug display on Cornell Box", _run_f17_t1_03),
        E2ETestCase("F17_T1_04", "NormalBuffer debug mode maps unit world normals [-1,1] to [0,1] RGB", "F17", 1, "viewport_editor", "Verify NormalBuffer +/-X/+Y/+Z encoding accuracy", _run_f17_t1_04),
        E2ETestCase("F17_T1_05", "BVHHeatmap debug mode renders spatially varying traversal-cost visualization", "F17", 1, "viewport_editor", "Verify BVHHeatmap visualization on PBR Showcase", _run_f17_t1_05),
        E2ETestCase("F17_T2_01", "HDR NaN, +Inf, -Inf, and negative RGB values sanitized safely in DisplayPass", "F17", 2, "viewport_editor", "Verify DisplayPass sanitizes NaN/+Inf/-Inf and negative RGB", _run_f17_t2_01),
        E2ETestCase("F17_T2_02", "Extreme luminance/exposure inputs (0.0, 1e-6, 1e2, 1e4) stay bounded & non-inverting", "F17", 2, "viewport_editor", "Verify extreme luminance dynamic range bounds without overflow", _run_f17_t2_02),
        E2ETestCase("F17_T2_03", "Invalid/zero input Texture2D or 0x0 target dimensions handled safely without GL error", "F17", 2, "viewport_editor", "Verify invalid Texture2D and 0x0 FBO safety in DisplayPass", _run_f17_t2_03),
        E2ETestCase("F17_T2_04", "shaders/post/{fullscreen.vert,display_tonemap.frag} compile and preserve clean GL state", "F17", 2, "viewport_editor", "Verify post shader compilation and clean GL state", _run_f17_t2_04),
        E2ETestCase("F17_T2_05", "Out-of-range debug display mode enum handled safely without corrupting framebuffer", "F17", 2, "viewport_editor", "Verify out-of-range DisplayMode enum fallback safety", _run_f17_t2_05),
    ]
