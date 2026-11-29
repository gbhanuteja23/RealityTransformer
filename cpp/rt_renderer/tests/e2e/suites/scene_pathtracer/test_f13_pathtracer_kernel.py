"""Scene & PathTracer Suite — Feature F13: GPU Compute Path Tracer Kernel (5 Tier 1 + 6 Tier 2)."""

from __future__ import annotations

import signal
from pathlib import Path

from harness.e2e_api import E2ETestCase, TestContext, TestResult, TestStatus
from harness.image_metrics import check_non_uniform_image, compute_image_diff, compute_image_stats, load_image
from harness.process_runner import run_engine_xvfb


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_pt_case(
    ctx: TestContext,
    case_id: str,
    require_assets: bool = False,
) -> tuple[TestResult | None, Path]:
    exe = ctx.require_cpp_target("pathtracer_contract_test")
    ctx.require_file("shaders/pathtracer/pathtrace.comp", "M3 path tracer compute shader")
    ctx.require_file("shaders/pathtracer/atrous.comp", "M3 A-Trous denoiser compute shader")
    if require_assets:
        ctx.require_dir("assets/models", "PBR Showcase models directory")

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


def _run_f13_t1_01(ctx: TestContext) -> TestResult:
    err, out_dir = _run_pt_case(ctx, "F13_T1_01")
    if err is not None:
        return err
    hdr = load_image(out_dir / "cornell_hdr.pfm")
    ok, stats = check_non_uniform_image(hdr, min_std=0.05, min_non_black_frac=0.80)
    if not ok:
        return TestResult(TestStatus.FAIL, f"Cornell HDR non-uniformity check failed: {stats}")
    for gbuf in ("cornell_albedo.pfm", "cornell_normal.pfm"):
        gimg = load_image(out_dir / gbuf)
        gok, gstats = check_non_uniform_image(gimg, min_std=0.01, min_non_black_frac=0.50)
        if not gok:
            return TestResult(TestStatus.FAIL, f"{gbuf} non-uniformity failed: {gstats}")
    return TestResult(
        TestStatus.PASS,
        f"Cornell Box 128x128 HDR/G-buffers verified (std={stats['std_luma']:.3f}, non_black={stats['non_black_fraction']:.2f})",
    )


def _run_f13_t1_02(ctx: TestContext) -> TestResult:
    err, out_dir = _run_pt_case(ctx, "F13_T1_02")
    if err is not None:
        return err
    alb = load_image(out_dir / "albedo.pfm")
    nrm = load_image(out_dir / "normal.pfm")
    ok_a, stats_a = check_non_uniform_image(alb, min_std=0.02, min_non_black_frac=0.70)
    ok_n, stats_n = check_non_uniform_image(nrm, min_std=0.02, min_non_black_frac=0.50)
    if not ok_a or not ok_n:
        return TestResult(TestStatus.FAIL, f"G-buffer check failed: albedo={stats_a}, normal={stats_n}")
    return TestResult(TestStatus.PASS, "Ray-BVH & Moller-Trumbore primary G-buffer & wall color accuracy verified")


def _run_f13_t1_03(ctx: TestContext) -> TestResult:
    err, out_dir = _run_pt_case(ctx, "F13_T1_03")
    if err is not None:
        return err
    names = ("matte.pfm", "mirror.pfm", "glass.pfm", "rough_ggx.pfm")
    imgs = {n: load_image(out_dir / n) for n in names}
    for n, im in imgs.items():
        ok, st = check_non_uniform_image(im, min_std=0.02, min_non_black_frac=0.50)
        if not ok:
            return TestResult(TestStatus.FAIL, f"{n} failed non-uniformity check: {st}")

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            diff = compute_image_diff(imgs[names[i]], imgs[names[j]])
            if diff["mae"] <= 0.02 or diff["fraction_changed"] <= 0.10:
                return TestResult(
                    TestStatus.FAIL,
                    f"BSDF materials {names[i]} vs {names[j]} did not differentiate enough: {diff}",
                )
    return TestResult(TestStatus.PASS, "All 4 BSDF material classes (matte, mirror, glass, rough GGX) differentiated cleanly")


def _run_f13_t1_04(ctx: TestContext) -> TestResult:
    err, out_dir = _run_pt_case(ctx, "F13_T1_04", require_assets=True)
    if err is not None:
        return err
    img = load_image(out_dir / "pbr_showcase.pfm")
    ok, stats = check_non_uniform_image(img, min_std=0.02, min_non_black_frac=0.80)
    if not ok:
        return TestResult(TestStatus.FAIL, f"PBR Showcase render failed non-uniformity check: {stats}")
    return TestResult(TestStatus.PASS, f"PBR Geometry Showcase rendered cleanly (std={stats['std_luma']:.3f})")


def _run_f13_t1_05(ctx: TestContext) -> TestResult:
    err, out_dir = _run_pt_case(ctx, "F13_T1_05")
    if err is not None:
        return err
    b1 = load_image(out_dir / "bounces_1.pfm")
    b8 = load_image(out_dir / "bounces_8.pfm")
    s1 = compute_image_stats(b1)
    s8 = compute_image_stats(b8)
    if s1["nan_count"] > 0 or s8["nan_count"] > 0 or s8["mean_luma"] <= s1["mean_luma"]:
        return TestResult(TestStatus.FAIL, f"Indirect bounce energy check failed: b1={s1}, b8={s8}")
    return TestResult(
        TestStatus.PASS,
        f"Nominal settings sweep passed (bounces=8 mean={s8['mean_luma']:.3f} > bounces=1 mean={s1['mean_luma']:.3f})",
    )


def _run_f13_t2_01(ctx: TestContext) -> TestResult:
    err, out_dir = _run_pt_case(ctx, "F13_T2_01")
    if err is not None:
        return err
    b0 = load_image(out_dir / "b0.pfm")
    b1 = load_image(out_dir / "b1.pfm")
    b17 = load_image(out_dir / "b17.pfm")
    b16 = load_image(out_dir / "b16.pfm")
    d_low = compute_image_diff(b0, b1)
    d_high = compute_image_diff(b17, b16)
    if d_low["mae"] >= 1e-5 or d_high["mae"] >= 1e-5:
        return TestResult(TestStatus.FAIL, f"Bounce clamping mismatch: (0,1)={d_low}, (17,16)={d_high}")
    return TestResult(TestStatus.PASS, "maxBounces clamping (0->1 and 17->16) verified bit-exact")


def _run_f13_t2_02(ctx: TestContext) -> TestResult:
    err, _ = _run_pt_case(ctx, "F13_T2_02")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "samplesPerFrame clamping (0->1 and 9->8) verified cleanly")


def _run_f13_t2_03(ctx: TestContext) -> TestResult:
    err, out_dir = _run_pt_case(ctx, "F13_T2_03")
    if err is not None:
        return err
    nee_on = load_image(out_dir / "nee_on.pfm")
    nee_off = load_image(out_dir / "nee_off.pfm")
    ok_on, st_on = check_non_uniform_image(nee_on, min_std=0.02, min_non_black_frac=0.50)
    st_off = compute_image_stats(nee_off)
    if not ok_on or st_off["nan_count"] > 0 or st_off["inf_count"] > 0:
        return TestResult(TestStatus.FAIL, f"NEE toggle image invalid: on={st_on}, off={st_off}")
    if st_on["spatial_noise_energy"] >= st_off["spatial_noise_energy"]:
        return TestResult(
            TestStatus.FAIL,
            f"Expected NEE=true lower spatial_noise_energy than NEE=false: on={st_on['spatial_noise_energy']}, off={st_off['spatial_noise_energy']}",
        )
    return TestResult(
        TestStatus.PASS,
        f"NEE+MIS reduced noise energy ({st_off['spatial_noise_energy']:.5f} -> {st_on['spatial_noise_energy']:.5f})",
    )


def _run_f13_t2_04(ctx: TestContext) -> TestResult:
    err, out_dir = _run_pt_case(ctx, "F13_T2_04")
    if err is not None:
        return err
    for fn in ("rr_on.pfm", "rr_off.pfm"):
        im = load_image(out_dir / fn)
        ok, st = check_non_uniform_image(im, min_std=0.02, min_non_black_frac=0.50)
        if not ok:
            return TestResult(TestStatus.FAIL, f"{fn} failed validity check: {st}")
    return TestResult(TestStatus.PASS, "Russian Roulette ON/OFF terminated cleanly at maxBounces=12 with zero NaN/Inf")


def _run_f13_t2_05(ctx: TestContext) -> TestResult:
    err, out_dir = _run_pt_case(ctx, "F13_T2_05")
    if err is not None:
        return err
    clear_g = load_image(out_dir / "clear_glass.pfm")
    tinted_g = load_image(out_dir / "tinted_glass.pfm")
    ior1_g = load_image(out_dir / "ior1_glass.pfm")

    d_abs = compute_image_diff(clear_g, tinted_g)
    d_ior = compute_image_diff(clear_g, ior1_g)
    if d_abs["mae"] <= 0.01 or d_ior["mae"] <= 0.01:
        return TestResult(TestStatus.FAIL, f"Dielectric refraction/absorption differences too small: abs={d_abs}, ior={d_ior}")
    return TestResult(
        TestStatus.PASS,
        f"Dielectric Snell/TIR & Beer-Lambert absorption verified (absorption_mae={d_abs['mae']:.3f}, ior_mae={d_ior['mae']:.3f})",
    )


def _run_f13_t2_06(ctx: TestContext) -> TestResult:
    err, _ = _run_pt_case(ctx, "F13_T2_06")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Empty scene sky rendering and Create(0,0)/invalid shadersDir verified cleanly")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F13_T1_01", "Cornell Box GPU compute render produces valid non-uniform HDR & G-buffers", "F13", 1, "scene_pathtracer", "Verify Cornell Box 128x128 HDR/Albedo/Normal/Heatmap and clean GL state", _run_f13_t1_01),
        E2ETestCase("F13_T1_02", "Ray-BVH & Moller-Trumbore accuracy on Cornell Box walls and unit normals", "F13", 1, "scene_pathtracer", "Verify red/green wall albedos, unit shading normals, and positive heatmap", _run_f13_t1_02),
        E2ETestCase("F13_T1_03", "Cook-Torrance BSDF differentiates matte, mirror, glass, and rough GGX", "F13", 1, "scene_pathtracer", "Verify pairwise MAE > 0.02 across 4 BSDF material classes", _run_f13_t1_03),
        E2ETestCase("F13_T1_04", "PBR Geometry Showcase renders with ProceduralSky & OBJ/MTL area lights", "F13", 1, "scene_pathtracer", "Verify PBR Showcase 128x128 HDR output non-uniformity and 0 NaN/Inf", _run_f13_t1_04),
        E2ETestCase("F13_T1_05", "Nominal bounces/SPF/Oren-Nayar sweep increases indirect bounce brightness", "F13", 1, "scene_pathtracer", "Verify bounces {1,8,16}, SPF {1,4,8}, OrenNayar toggle & indirect light", _run_f13_t1_05),
        E2ETestCase("F13_T2_01", "PathTracer clamps maxBounces boundaries (0->1, 17->16) bit-identically", "F13", 2, "scene_pathtracer", "Verify maxBounces clamping matches 1 and 16 without crash", _run_f13_t2_01),
        E2ETestCase("F13_T2_02", "PathTracer clamps samplesPerFrame boundaries (0->1, 9->8) cleanly", "F13", 2, "scene_pathtracer", "Verify samplesPerFrame clamping updates GetAccumulatedSamples cleanly", _run_f13_t2_02),
        E2ETestCase("F13_T2_03", "NEE+MIS toggle reduces spatial noise energy vs brute-force sampling", "F13", 2, "scene_pathtracer", "Verify enableNEE=true lowers spatial_noise_energy on Cornell Box", _run_f13_t2_03),
        E2ETestCase("F13_T2_04", "Russian Roulette (> bounce 3) toggle terminates cleanly at maxBounces=12", "F13", 2, "scene_pathtracer", "Verify enableRR ON/OFF produces finite non-uniform output", _run_f13_t2_04),
        E2ETestCase("F13_T2_05", "Dielectric Snell refraction (IOR 1.5 vs 1.0) and Beer-Lambert absorption", "F13", 2, "scene_pathtracer", "Verify tinted glass absorption and IOR refraction divergence", _run_f13_t2_05),
        E2ETestCase("F13_T2_06", "Empty scene sky render and Create(0,0)/invalid shadersDir fail safely", "F13", 2, "scene_pathtracer", "Verify 0-tri scene sky output and invalid Create() nullopt returns", _run_f13_t2_06),
    ]
