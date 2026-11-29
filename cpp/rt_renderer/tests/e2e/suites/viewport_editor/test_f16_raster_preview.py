"""Viewport & Editor Suite — Feature F16: Raster Preview Pipeline (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import shutil
import signal

from harness.e2e_api import E2ETestCase, TestContext, TestResult, TestStatus
from harness.image_metrics import (
    ImageData,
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


def _run_renderer_case(ctx: TestContext, case_id: str, extra_args: list[str] | None = None) -> tuple[TestResult | None, str]:
    ctx.require_dir("shaders/raster", "M4 Raster Preview shaders")
    exe = ctx.require_cpp_target("viewport_renderer_test")
    args = ["--case", case_id]
    if extra_args:
        args.extend(extra_args)
    res = run_engine_xvfb(exe, args, cwd=ctx.repo_root, timeout_s=45.0, gl_backend=ctx.gl_backend)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out after 45s"), ""
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}"), ""
    if res.returncode != 0:
        return (
            TestResult(
                TestStatus.FAIL,
                f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-400:]}",
            ),
            "",
        )
    return None, (res.stdout + "\n" + res.stderr)


def _run_f16_t1_01(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f16_t1_01_")
    try:
        err, _ = _run_renderer_case(ctx, "F16_T1_01", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        ppm = tmp / "f16_t1_01.ppm"
        if not ppm.is_file():
            return TestResult(TestStatus.FAIL, "F16_T1_01 did not produce f16_t1_01.ppm")
        img = load_image(ppm)
        if img.width != 128 or img.height != 128:
            return TestResult(TestStatus.FAIL, f"Expected 128x128 raster output, got {img.width}x{img.height}")
        ok_nu, stats = check_non_uniform_image(img)
        if not ok_nu:
            return TestResult(TestStatus.FAIL, f"Raster Cornell preview failed non-uniformity: {stats}")

        lr, lg, lb = _sample_roi_rgb(img, 20, 64, radius=4)
        rr, rg, rb = _sample_roi_rgb(img, 108, 64, radius=4)
        if not (lr > lg and lr > lb):
            return TestResult(TestStatus.FAIL, f"Cornell left wall ROI expected red dominance, got ({lr:.3f},{lg:.3f},{lb:.3f})")
        if not (rg > rr and rg > rb):
            return TestResult(TestStatus.FAIL, f"Cornell right wall ROI expected green dominance, got ({rr:.3f},{rg:.3f},{rb:.3f})")

        # If M5 non-stub CLI is also active, verify CLI --scene cornell --mode raster --screenshot
        if ctx.binary_path is not None and ctx.binary_path.is_file():
            cli_shot = tmp / "cli_raster.ppm"
            cli_res = run_engine_xvfb(
                ctx.binary_path,
                ["--headless", "--scene", "cornell", "--mode", "raster", "--frames", "2", "--screenshot", str(cli_shot)],
                cwd=ctx.repo_root,
                timeout_s=30.0,
                gl_backend=ctx.gl_backend,
            )
            combined = cli_res.stdout + "\n" + cli_res.stderr
            if "deferred to" not in combined.lower():
                if cli_res.timed_out or _is_crash(cli_res) or cli_res.returncode != 0:
                    return TestResult(TestStatus.FAIL, f"CLI raster screenshot failed (rc={cli_res.returncode})")
                if not cli_shot.is_file():
                    return TestResult(TestStatus.FAIL, "CLI --mode raster --screenshot did not write file")
                cli_img = load_image(cli_shot)
                ok_cli, cli_stats = check_non_uniform_image(cli_img)
                if not ok_cli:
                    return TestResult(TestStatus.FAIL, f"CLI raster screenshot failed non-uniformity: {cli_stats}")

        return TestResult(TestStatus.PASS, "RasterPBR preview rendered Cornell Box with valid color & wall shading")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f16_t1_02(ctx: TestContext) -> TestResult:
    ctx.require_file("shaders/raster/wireframe.frag", "M4 wireframe shader")
    tmp = ctx.make_temp_dir("f16_t1_02_")
    try:
        err, _ = _run_renderer_case(ctx, "F16_T1_02", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        wire_img = load_image(tmp / "f16_t1_02_wire.ppm")
        pbr_img = load_image(tmp / "f16_t1_02_pbr.ppm")
        bg_img = load_image(tmp / "f16_t1_02_bg.ppm")

        ok_nu, stats = check_non_uniform_image(wire_img)
        if not ok_nu:
            return TestResult(TestStatus.FAIL, f"Wireframe preview failed non-uniformity: {stats}")

        diff_bg = compute_image_diff(wire_img, bg_img)
        if not (0.05 <= diff_bg["fraction_changed"] <= 0.85):
            return TestResult(
                TestStatus.FAIL,
                f"Wireframe coverage vs background expected in [0.05, 0.85], got {diff_bg['fraction_changed']:.3f}",
            )
        diff_pbr = compute_image_diff(wire_img, pbr_img)
        if diff_pbr["fraction_changed"] < 0.05:
            return TestResult(TestStatus.FAIL, f"Wireframe too similar to solid PBR: {diff_pbr}")
        return TestResult(
            TestStatus.PASS,
            f"Wireframe preview rendered sparse high-contrast edges (coverage={diff_bg['fraction_changed']:.3f})",
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f16_t1_03(ctx: TestContext) -> TestResult:
    ctx.require_file("shaders/raster/sky_gradient.vert", "M4 sky gradient vertex shader")
    ctx.require_file("shaders/raster/sky_gradient.frag", "M4 sky gradient fragment shader")
    tmp = ctx.make_temp_dir("f16_t1_03_")
    try:
        err, _ = _run_renderer_case(ctx, "F16_T1_03", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f16_t1_03_sky.ppm")
        stats = compute_image_stats(img)
        if stats["nan_count"] > 0 or stats["inf_count"] > 0:
            return TestResult(TestStatus.FAIL, f"Sky gradient contains NaN/Inf: {stats}")

        top_r, top_g, top_b = _sample_roi_rgb(img, img.width // 2, 4, radius=3)
        hor_r, hor_g, hor_b = _sample_roi_rgb(img, img.width // 2, img.height // 2, radius=3)
        top_luma = 0.2126 * top_r + 0.7152 * top_g + 0.0722 * top_b
        hor_luma = 0.2126 * hor_r + 0.7152 * hor_g + 0.0722 * hor_b

        if not (top_b > top_r):
            return TestResult(TestStatus.FAIL, f"Zenith top row expected blue tint (B > R), got ({top_r:.3f},{top_g:.3f},{top_b:.3f})")
        if not (hor_luma > top_luma + 0.05):
            return TestResult(
                TestStatus.FAIL,
                f"Expected smooth zenith-to-horizon brightening (diff > 0.05), top={top_luma:.3f} vs horizon={hor_luma:.3f}",
            )
        return TestResult(TestStatus.PASS, f"Sky gradient verified (zenith luma={top_luma:.3f} < horizon={hor_luma:.3f})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f16_t1_04(ctx: TestContext) -> TestResult:
    shaders_dir = ctx.require_dir("shaders", "Repository shaders directory")
    err, _ = _run_renderer_case(ctx, "F16_T1_04", ["--shaders-dir", str(shaders_dir)])
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "All shaders/raster/ programs compiled, linked, and passed UBO layout verification")


def _run_f16_t1_05(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f16_t1_05_")
    try:
        err, _ = _run_renderer_case(ctx, "F16_T1_05", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        near_red = load_image(tmp / "f16_t1_05_near_red.ppm")
        near_blue = load_image(tmp / "f16_t1_05_near_blue.ppm")

        rr, _, rb = _sample_roi_rgb(near_red, near_red.width // 2, near_red.height // 2, radius=4)
        br, _, bb = _sample_roi_rgb(near_blue, near_blue.width // 2, near_blue.height // 2, radius=4)

        if not (rr > 2.0 * max(rb, 1e-4)):
            return TestResult(TestStatus.FAIL, f"Near red quad failed depth occlusion check: R={rr:.3f}, B={rb:.3f}")
        if not (bb > 2.0 * max(br, 1e-4)):
            return TestResult(TestStatus.FAIL, f"Moved near blue quad failed depth occlusion check: B={bb:.3f}, R={br:.3f}")
        return TestResult(TestStatus.PASS, "Raster preview entity transforms and depth occlusion verified")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f16_t2_01(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f16_t2_01_")
    try:
        err, _ = _run_renderer_case(ctx, "F16_T2_01", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        for name in ("f16_t2_01_pbr.ppm", "f16_t2_01_wire.ppm"):
            img = load_image(tmp / name)
            stats = compute_image_stats(img)
            if stats["nan_count"] > 0 or stats["inf_count"] > 0:
                return TestResult(TestStatus.FAIL, f"Empty scene raster {name} produced NaN/Inf: {stats}")
        return TestResult(TestStatus.PASS, "Empty scene renders cleanly in RasterPBR and Wireframe with clean GL state")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f16_t2_02(ctx: TestContext) -> TestResult:
    err, _ = _run_renderer_case(ctx, "F16_T2_02")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Degenerate viewports (0x0, 1x1, 1024x4) handled safely with zero GL errors")


def _run_f16_t2_03(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f16_t2_03_")
    try:
        err, _ = _run_renderer_case(ctx, "F16_T2_03", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f16_t2_03.ppm")
        stats = compute_image_stats(img)
        if stats["nan_count"] > 0 or stats["inf_count"] > 0:
            return TestResult(TestStatus.FAIL, f"Output contains NaN/Inf: {stats}")

        c = img.channels
        px = img.pixels
        for i in range(img.width * img.height):
            r, g, b = px[i * c], px[i * c + 1], px[i * c + 2]
            if r > 0.85 and g < 0.15 and b > 0.85:
                return TestResult(TestStatus.FAIL, "Hidden entity (visible=false) bright magenta pixel leaked into framebuffer")
        return TestResult(TestStatus.PASS, "Invalid materialIndex/meshIndex and visible=false entities handled safely")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f16_t2_04(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f16_t2_04_")
    try:
        err, _ = _run_renderer_case(ctx, "F16_T2_04", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f16_t2_04.pfm")
        stats = compute_image_stats(img)
        if stats["nan_count"] > 0 or stats["inf_count"] > 0:
            return TestResult(TestStatus.FAIL, f"Extreme PBR/degenerate triangle produced NaN/Inf: {stats}")
        return TestResult(TestStatus.PASS, "Extreme material params & zero-area triangle produced finite HDR output")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_f16_t2_05(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("f16_t2_05_")
    try:
        err, _ = _run_renderer_case(ctx, "F16_T2_05", ["--out-dir", str(tmp)])
        if err is not None:
            return err

        img = load_image(tmp / "f16_t2_05.ppm")
        if img.width != 512 or img.height != 288:
            return TestResult(TestStatus.FAIL, f"Expected final resize 512x288, got {img.width}x{img.height}")
        ok_nu, stats = check_non_uniform_image(img)
        if not ok_nu:
            return TestResult(TestStatus.FAIL, f"Post-resize raster output failed non-uniformity: {stats}")
        return TestResult(TestStatus.PASS, "Rapid viewport resize sequence (including 0x0) preserved clean GL state")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F16_T1_01", "Fast PBR raster preview renders Cornell Box with valid color & depth shading", "F16", 1, "viewport_editor", "Verify RasterPreviewPass Cornell Box PBR color and depth shading", _run_f16_t1_01),
        E2ETestCase("F16_T1_02", "Wireframe preview mode renders sparse high-contrast edge geometry", "F16", 1, "viewport_editor", "Verify wireframe mode renders sparse edge geometry vs solid PBR/background", _run_f16_t1_02),
        E2ETestCase("F16_T1_03", "Procedural sky gradient renders smooth zenith-to-horizon vertical gradient", "F16", 1, "viewport_editor", "Verify sky_gradient shader renders vertical zenith-to-horizon gradient", _run_f16_t1_03),
        E2ETestCase("F16_T1_04", "All shaders/raster/ shaders compile, link, and satisfy CameraUBO & RasterObjectUBO layouts", "F16", 1, "viewport_editor", "Verify shaders/raster/ compilation and UBO layout introspection", _run_f16_t1_04),
        E2ETestCase("F16_T1_05", "Raster preview respects entity transforms, depth occlusion, and material metallic/albedo", "F16", 1, "viewport_editor", "Verify RasterPreviewPass depth test and RasterObjectUBO model transforms", _run_f16_t1_05),
        E2ETestCase("F16_T2_01", "Empty scene (0 entities, 0 meshes) in Raster PBR and Wireframe renders cleanly", "F16", 2, "viewport_editor", "Verify empty scene renders safely in Raster PBR and Wireframe", _run_f16_t2_01),
        E2ETestCase("F16_T2_02", "Degenerate viewports (0x0, 1x1, 1024x4) handled without FBO/GL error or NaN", "F16", 2, "viewport_editor", "Verify degenerate viewport resize safety in RasterPreviewPass", _run_f16_t2_02),
        E2ETestCase("F16_T2_03", "Invalid materialIndex (-1, 999), un-uploaded mesh, and visible=false entities handled safely", "F16", 2, "viewport_editor", "Verify invalid indices and visible=false entity skipping", _run_f16_t2_03),
        E2ETestCase("F16_T2_04", "Extreme/out-of-range material parameters & degenerate zero-area triangle produce finite pixels", "F16", 2, "viewport_editor", "Verify extreme material params and collapsed triangles emit zero NaN/Inf", _run_f16_t2_04),
        E2ETestCase("F16_T2_05", "Rapid viewport resize sequence (640x360 -> 128x128 -> 0x0 -> 512x288) preserves clean GL state", "F16", 2, "viewport_editor", "Verify rapid resize churn including 0x0 preserves clean GL state", _run_f16_t2_05),
    ]
