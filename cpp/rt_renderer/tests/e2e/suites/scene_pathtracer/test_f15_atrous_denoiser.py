"""Scene & PathTracer Suite — Feature F15: 3-Pass A-Trous Wavelet Denoiser (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import signal
from pathlib import Path

from harness.e2e_api import E2ETestCase, TestContext, TestResult, TestStatus
from harness.image_metrics import (
    ImageData,
    check_denoiser_smoothing,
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


def _uniform_box_blur_5x5(img: ImageData) -> ImageData:
    w, h, c = img.width, img.height, img.channels
    out = [0.0] * (w * h * c)
    for y in range(h):
        for x in range(w):
            sums = [0.0] * c
            cnt = 0
            for dy in range(-2, 3):
                yy = min(max(y + dy, 0), h - 1)
                for dx in range(-2, 3):
                    xx = min(max(x + dx, 0), w - 1)
                    base = (yy * w + xx) * c
                    for ch in range(c):
                        sums[ch] += img.pixels[base + ch]
                    cnt += 1
            dst = (y * w + x) * c
            inv = 1.0 / float(cnt)
            for ch in range(c):
                out[dst + ch] = sums[ch] * inv
    return ImageData(width=w, height=h, channels=c, is_hdr=img.is_hdr, pixels=out)


def _run_den_case(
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


def _run_f15_t1_01(ctx: TestContext) -> TestResult:
    err, out_dir = _run_den_case(ctx, "F15_T1_01")
    if err is not None:
        return err
    noisy = load_image(out_dir / "cornell_noisy.pfm")
    denoised = load_image(out_dir / "cornell_denoised.pfm")
    ok, metrics = check_denoiser_smoothing(noisy, denoised, min_flat_var_reduction=1.5, min_edge_retention=0.75)
    if not ok:
        return TestResult(TestStatus.FAIL, f"Cornell 2-spp denoiser smoothing check failed: {metrics}")
    return TestResult(
        TestStatus.PASS,
        f"Cornell 2-spp 3-pass A-Trous denoising passed (var_red={metrics['flat_var_reduction']:.2f}, edge_ret={metrics['edge_retention']:.2f})",
    )


def _run_f15_t1_02(ctx: TestContext) -> TestResult:
    err, out_dir = _run_den_case(ctx, "F15_T1_02")
    if err is not None:
        return err
    noisy = load_image(out_dir / "synth_noisy.pfm")
    denoised = load_image(out_dir / "synth_denoised.pfm")
    ok, metrics = check_denoiser_smoothing(noisy, denoised, min_flat_var_reduction=2.0, min_edge_retention=0.85)
    if not ok:
        return TestResult(TestStatus.FAIL, f"Synthetic step-edge G-buffer denoiser check failed: {metrics}")
    return TestResult(
        TestStatus.PASS,
        f"Albedo+Normal edge-stopping verified (var_red={metrics['flat_var_reduction']:.2f}, edge_ret={metrics['edge_retention']:.2f})",
    )


def _run_f15_t1_03(ctx: TestContext) -> TestResult:
    err, out_dir = _run_den_case(ctx, "F15_T1_03")
    if err is not None:
        return err
    on_img = load_image(out_dir / "den_on.pfm")
    off_img = load_image(out_dir / "den_off.pfm")
    st_on = compute_image_stats(on_img)
    st_off = compute_image_stats(off_img)
    if st_on["nan_count"] > 0 or st_off["nan_count"] > 0:
        return TestResult(TestStatus.FAIL, "NaN detected in denoiser toggle output")
    if st_on["spatial_noise_energy"] >= st_off["spatial_noise_energy"]:
        return TestResult(
            TestStatus.FAIL,
            f"Denoiser ON did not reduce spatial noise energy: on={st_on['spatial_noise_energy']}, off={st_off['spatial_noise_energy']}",
        )
    return TestResult(
        TestStatus.PASS,
        f"Real-time denoiser toggle ON/OFF verified (noise {st_off['spatial_noise_energy']:.5f} -> {st_on['spatial_noise_energy']:.5f})",
    )


def _run_f15_t1_04(ctx: TestContext) -> TestResult:
    err, _ = _run_den_case(ctx, "F15_T1_04", require_assets=True)
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Sky/background silhouette preservation (normal.w == 0) verified cleanly")


def _run_f15_t1_05(ctx: TestContext) -> TestResult:
    err, _ = _run_den_case(ctx, "F15_T1_05")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "ATrousDenoiser::Resize (128x128 -> 240x135 -> 64x64) verified cleanly")


def _run_f15_t2_01(ctx: TestContext) -> TestResult:
    err, out_dir = _run_den_case(ctx, "F15_T2_01")
    if err is not None:
        return err
    noisy = load_image(out_dir / "synth_noisy.pfm")
    denoised = load_image(out_dir / "synth_denoised.pfm")
    box_blurred = _uniform_box_blur_5x5(noisy)

    ok_atrous, m_atrous = check_denoiser_smoothing(noisy, denoised, min_flat_var_reduction=1.5, min_edge_retention=0.75)
    ok_box, m_box = check_denoiser_smoothing(noisy, box_blurred, min_flat_var_reduction=1.5, min_edge_retention=0.75)
    if not ok_atrous:
        return TestResult(TestStatus.FAIL, f"ATrousDenoiser unexpectedly failed step-edge check: {m_atrous}")
    if ok_box or m_box.get("edge_retention", 1.0) >= 0.75:
        return TestResult(TestStatus.FAIL, f"Uniform 5x5 box blur unexpectedly passed edge retention: {m_box}")
    return TestResult(
        TestStatus.PASS,
        f"Uniform-blur discriminator verified (ATrous edge_ret={m_atrous['edge_retention']:.2f} vs Box5x5={m_box['edge_retention']:.2f})",
    )


def _run_f15_t2_02(ctx: TestContext) -> TestResult:
    err, _ = _run_den_case(ctx, "F15_T2_02")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Extreme DenoiserSettings (phi=0 and phi=1e6) executed with zero NaN/Inf")


def _run_f15_t2_03(ctx: TestContext) -> TestResult:
    err, _ = _run_den_case(ctx, "F15_T2_03")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Extreme resolutions (1x1, 137x79, Resize(0,0)) executed cleanly")


def _run_f15_t2_04(ctx: TestContext) -> TestResult:
    err, _ = _run_den_case(ctx, "F15_T2_04")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "ATrousDenoiser::Create(0,0) and missing shadersDir returned nullopt cleanly")


def _run_f15_t2_05(ctx: TestContext) -> TestResult:
    err, _ = _run_den_case(ctx, "F15_T2_05")
    if err is not None:
        return err
    return TestResult(TestStatus.PASS, "Denoiser bypass bit-identity and all-zero input safety verified")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F15_T1_01", "Cornell Box 2 spp noisy vs 3-pass A-Trous denoiser passes check_denoiser_smoothing", "F15", 1, "scene_pathtracer", "Verify flat variance reduction >= 1.5 and edge retention >= 0.75 on Cornell Box", _run_f15_t1_01),
        E2ETestCase("F15_T1_02", "Albedo & Normal G-buffer edge-stopping preserves synthetic step edge cleanly", "F15", 1, "scene_pathtracer", "Verify ATrousDenoiser::Denoise achieves >= 2.0 var reduction and >= 0.85 edge retention", _run_f15_t1_02),
        E2ETestCase("F15_T1_03", "Real-time enableDenoiser ON/OFF switches output texture and reduces noise", "F15", 1, "scene_pathtracer", "Verify GetOutputTexture switching and spatial noise reduction", _run_f15_t1_03),
        E2ETestCase("F15_T1_04", "Sky/background silhouette (normal.w == 0) preserved without color bleeding", "F15", 1, "scene_pathtracer", "Verify sky pixels remain exact across synthetic & PBR Showcase silhouettes", _run_f15_t1_04),
        E2ETestCase("F15_T1_05", "ATrousDenoiser::Resize (128x128 -> 240x135 -> 64x64) outputs finite pixels", "F15", 1, "scene_pathtracer", "Verify denoiser resize updates ping/pong textures cleanly", _run_f15_t1_05),
        E2ETestCase("F15_T2_01", "Uniform-blur discriminator: ATrous passes while 5x5 box blur fails edge retention", "F15", 2, "scene_pathtracer", "Verify edge-preserving wavelet filter beats 5x5 uniform blur on step edge", _run_f15_t2_01),
        E2ETestCase("F15_T2_02", "Extreme DenoiserSettings (phi=0 and phi=1e6) execute cleanly without NaN/Inf", "F15", 2, "scene_pathtracer", "Verify shader phi clamping and exp() overflow guards", _run_f15_t2_02),
        E2ETestCase("F15_T2_03", "Extreme resolution boundaries (1x1, 137x79, Resize(0,0)) avoid OOB crash", "F15", 2, "scene_pathtracer", "Verify non-multiple-of-8 dispatch bounds and zero-dim resize no-op", _run_f15_t2_03),
        E2ETestCase("F15_T2_04", "ATrousDenoiser::Create(0,0) and nonexistent shadersDir return nullopt", "F15", 2, "scene_pathtracer", "Verify invalid Create() parameters fail gracefully", _run_f15_t2_04),
        E2ETestCase("F15_T2_05", "Bypass mode is bit-identical to HDR and all-zero input outputs exact 0.0", "F15", 2, "scene_pathtracer", "Verify enableDenoiser=false bypass and all-zero input stability", _run_f15_t2_05),
    ]
