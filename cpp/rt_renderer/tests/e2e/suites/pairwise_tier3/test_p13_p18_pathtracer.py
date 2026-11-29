"""Pairwise Tier 3 Suite — M3 PathTracer Cross-Feature Pairwise Tests (P06, P11, P13..P18)."""

from __future__ import annotations

import signal

from harness.e2e_api import E2ETestCase, TestContext, TestResult, TestStatus
from harness.image_metrics import (
    check_convergence,
    check_denoiser_smoothing,
    check_non_uniform_image,
    load_pfm,
)
from harness.process_runner import run_engine_xvfb


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_m3_case(ctx: TestContext, case_id: str, extra_args: list[str] | None = None) -> TestResult:
    exe = ctx.require_cpp_target("pairwise_m3_test")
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
    return TestResult(TestStatus.PASS, f"{case_id} passed via pairwise_m3_test")


def _run_p06(ctx: TestContext) -> TestResult:
    return _run_m3_case(ctx, "P06")


def _run_p11(ctx: TestContext) -> TestResult:
    return _run_m3_case(ctx, "P11")


def _run_p13(ctx: TestContext) -> TestResult:
    return _run_m3_case(ctx, "P13")


def _run_p14(ctx: TestContext) -> TestResult:
    return _run_m3_case(ctx, "P14")


def _run_p15(ctx: TestContext) -> TestResult:
    return _run_m3_case(ctx, "P15")


def _run_p16(ctx: TestContext) -> TestResult:
    return _run_m3_case(ctx, "P16")


def _run_p17(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("p17_")
    pfm_low = tmp / "cornell_1spp.pfm"
    pfm_high = tmp / "cornell_32spp.pfm"

    cpp_res = _run_m3_case(ctx, "P17", ["--out-a", str(pfm_low), "--out-b", str(pfm_high)])
    if cpp_res.status != TestStatus.PASS:
        return cpp_res

    if not pfm_low.is_file() or not pfm_high.is_file():
        return TestResult(TestStatus.FAIL, "P17 did not produce both HDR PFM outputs")

    img_low = load_pfm(pfm_low)
    img_high = load_pfm(pfm_high)

    non_unif_ok, low_stats = check_non_uniform_image(img_low)
    if not non_unif_ok:
        return TestResult(TestStatus.FAIL, f"P17 1-spp HDR image failed non-uniformity: {low_stats}")

    conv_ok, conv_metrics = check_convergence(img_low, img_high)
    if not conv_ok:
        return TestResult(TestStatus.FAIL, f"P17 convergence check failed: {conv_metrics}")

    return TestResult(
        TestStatus.PASS,
        f"Progressive convergence verified (noise_ratio={conv_metrics['noise_reduction_ratio']:.2f}, "
        f"struct_corr={conv_metrics['struct_corr']:.2f}, mean_drift={conv_metrics['mean_drift']:.4f})",
        details=conv_metrics,
    )


def _run_p18(ctx: TestContext) -> TestResult:
    tmp = ctx.make_temp_dir("p18_")
    pfm_raw = tmp / "cornell_raw.pfm"
    pfm_den = tmp / "cornell_denoised.pfm"

    cpp_res = _run_m3_case(ctx, "P18", ["--out-a", str(pfm_raw), "--out-b", str(pfm_den)])
    if cpp_res.status != TestStatus.PASS:
        return cpp_res

    if not pfm_raw.is_file() or not pfm_den.is_file():
        return TestResult(TestStatus.FAIL, "P18 did not produce raw and denoised HDR PFM outputs")

    img_raw = load_pfm(pfm_raw)
    img_den = load_pfm(pfm_den)

    den_ok, den_metrics = check_denoiser_smoothing(img_raw, img_den)
    if not den_ok:
        return TestResult(TestStatus.FAIL, f"P18 denoiser smoothing check failed: {den_metrics}")

    return TestResult(
        TestStatus.PASS,
        f"ATrousDenoiser verified (flat_var_reduction={den_metrics['flat_var_reduction']:.2f}, "
        f"edge_retention={den_metrics['edge_retention']:.2f})",
        details=den_metrics,
    )


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase(
            "P06",
            "ComputeShader compiled via ShaderPreprocessor passes GPULayoutVerifier across all SSBOs/UBOs",
            "F5",
            3,
            "pairwise_tier3",
            "Verify pathtrace.comp and atrous.comp pass GPULayoutVerifier and exact SSBO strides",
            _run_p06,
            features=("F5", "F11"),
        ),
        E2ETestCase(
            "P11",
            "Material field updates pack byte-accurately into 64B MaterialGPU",
            "F8",
            3,
            "pairwise_tier3",
            "Verify MaterialGPU SSBO packing and live material-dirty update without BVH rebuild",
            _run_p11,
            features=("F8", "F11"),
        ),
        E2ETestCase(
            "P13",
            "Loaded .obj geometry feeds BVHBuilder producing enclosing SAH binary BVH",
            "F9",
            3,
            "pairwise_tier3",
            "Verify OBJ meshes build an enclosing SAH binary BVH matching brute-force ray hits",
            _run_p13,
            features=("F9", "F12"),
        ),
        E2ETestCase(
            "P14",
            "Cornell Box & PBR Showcase pack into BVHNodeGPU/TriangleGPU/LightGPU SSBOs with area lights",
            "F10",
            3,
            "pairwise_tier3",
            "Verify Cornell Box and PBR Showcase area lights, selectionPdf sums, and GPU SSBO packing",
            _run_p14,
            features=("F10", "F11", "F12"),
        ),
        E2ETestCase(
            "P15",
            "Mirror, glass (IOR 1.5), and rough dielectric spheres yield distinct pixel distributions",
            "F8",
            3,
            "pairwise_tier3",
            "Verify Mirror, Glass IOR 1.5, and Rough Dielectric spheres in Cornell Box render distinct distributions",
            _run_p15,
            features=("F8", "F12", "F13"),
        ),
        E2ETestCase(
            "P16",
            "Camera transform change resets sampleCount = 0 and diverges rendered output",
            "F7",
            3,
            "pairwise_tier3",
            "Verify camera movement resets accumulated samples to 0 and diverges rendered image",
            _run_p16,
            features=("F7", "F13", "F14"),
        ),
        E2ETestCase(
            "P17",
            "Increasing samples/frame & frame count monotonically reduces spatial noise",
            "F13",
            3,
            "pairwise_tier3",
            "Verify 1-spp vs 32-spp Cornell Box HDR PFMs pass image_metrics.check_convergence",
            _run_p17,
            features=("F13", "F14"),
        ),
        E2ETestCase(
            "P18",
            "RGBA32F accumulation + G-buffers feed 3-pass ATrousDenoiser",
            "F14",
            3,
            "pairwise_tier3",
            "Verify raw vs 3-pass ATrousDenoiser HDR PFMs pass image_metrics.check_denoiser_smoothing",
            _run_p18,
            features=("F14", "F15"),
        ),
    ]
