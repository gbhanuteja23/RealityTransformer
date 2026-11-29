#!/usr/bin/env python3
"""RealityTransformer Unified Opaque-Box E2E Test Runner (100% Python 3.10 stdlib)."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import os
import random
import shutil
import struct
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Sequence

sys.dont_write_bytecode = True

E2E_ROOT = Path(__file__).resolve().parent
if str(E2E_ROOT) not in sys.path:
    sys.path.insert(0, str(E2E_ROOT))

from harness.cmake_probe import probe_build  # noqa: E402
from harness.e2e_api import (  # noqa: E2E
    E2ETestCase,
    TestContext,
    TestResult,
    TestStatus,
    evaluate_exit_code,
)
from harness.image_metrics import (  # noqa: E402
    ImageData,
    check_convergence,
    check_denoiser_smoothing,
    check_non_uniform_image,
    compute_image_diff,
    load_image,
    load_pfm,
    load_png,
    load_ppm,
    save_pfm,
    save_png,
    save_ppm,
)
from harness.process_runner import VALID_GL_BACKENDS, probe_gl_environment  # noqa: E402

VALID_FEATURES = {f"F{i}" for i in range(1, 20)}
VALID_TIERS = {1, 2, 3, 4}


def _find_repo_root() -> Path:
    # tests/e2e/run_e2e.py -> repo root is two levels up
    return E2E_ROOT.parent.parent.resolve()


def _normalize_feature(raw: str) -> str:
    val = raw.strip().upper()
    if val not in VALID_FEATURES:
        raise ValueError(f"Invalid feature '{raw}'; expected F1..F19")
    return val


def discover_tests(suites_dir: Path | None = None) -> list[E2ETestCase]:
    """Discover and validate all test_*.py modules under tests/e2e/suites/*/."""
    root = suites_dir or (E2E_ROOT / "suites")
    if not root.is_dir():
        return []

    discovered: list[E2ETestCase] = []
    seen_ids: set[str] = set()

    for suite_path in sorted(root.iterdir()):
        if not suite_path.is_dir() or suite_path.name.startswith((".", "_")):
            continue
        suite_name = suite_path.name
        for test_file in sorted(suite_path.glob("test_*.py")):
            mod_name = f"rt_e2e_{suite_name}_{test_file.stem}"
            spec = importlib.util.spec_from_file_location(mod_name, str(test_file))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Cannot load spec for {test_file}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)

            if not hasattr(mod, "collect_tests"):
                raise RuntimeError(f"Test module {test_file} missing collect_tests()")

            cases = mod.collect_tests()
            if not isinstance(cases, list):
                raise RuntimeError(f"{test_file}.collect_tests() must return a list")

            for tc in cases:
                if not isinstance(tc, E2ETestCase):
                    raise RuntimeError(f"{test_file} yielded non-E2ETestCase object: {tc!r}")
                if tc.id in seen_ids:
                    raise RuntimeError(f"Duplicate test id '{tc.id}' in {test_file}")
                if tc.tier not in VALID_TIERS:
                    raise RuntimeError(f"Invalid tier {tc.tier} on {tc.id} in {test_file}")
                if tc.feature not in VALID_FEATURES:
                    raise RuntimeError(f"Invalid feature {tc.feature} on {tc.id} in {test_file}")
                for feat in tc.features:
                    if feat not in VALID_FEATURES:
                        raise RuntimeError(f"Invalid feature {feat} in features tuple on {tc.id}")
                if tc.suite != suite_name:
                    raise RuntimeError(
                        f"Test {tc.id} suite '{tc.suite}' mismatches folder '{suite_name}'"
                    )
                seen_ids.add(tc.id)
                discovered.append(tc)

    return discovered


def filter_tests(
    cases: list[E2ETestCase],
    tiers: Sequence[int] | None = None,
    suites: Sequence[str] | None = None,
    features: Sequence[str] | None = None,
) -> list[E2ETestCase]:
    """Filter discovered tests by tier, suite, and feature (OR within each filter, AND across)."""
    tier_set = set(tiers) if tiers else None
    suite_set = {s.strip() for s in suites} if suites else None
    feature_set = {_normalize_feature(f) for f in features} if features else None

    out: list[E2ETestCase] = []
    for tc in cases:
        if tier_set is not None and tc.tier not in tier_set:
            continue
        if suite_set is not None and tc.suite not in suite_set:
            continue
        if feature_set is not None and not (set(tc.features) & feature_set):
            continue
        out.append(tc)
    return out


# ---------------------------------------------------------------------------
# Built-in Harness Self-Test (5 Contracts, Zero Build Artifacts Required)
# ---------------------------------------------------------------------------


def _make_png_with_filter(width: int, height: int, rgb_bytes: bytes, filter_type: int) -> bytes:
    """Construct a valid PNG using a specific scanline filter (0..4) to test decoder unfiltering."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    stride = width * 3
    bpp = 3
    raw = bytearray()
    for y in range(height):
        raw.append(filter_type)
        row_off = y * stride
        prev_off = (y - 1) * stride
        for x in range(stride):
            cur = rgb_bytes[row_off + x]
            left = rgb_bytes[row_off + x - bpp] if x >= bpp else 0
            up = rgb_bytes[prev_off + x] if y > 0 else 0
            up_left = rgb_bytes[prev_off + x - bpp] if (y > 0 and x >= bpp) else 0
            if filter_type == 0:
                filt = cur
            elif filter_type == 1:
                filt = (cur - left) & 0xFF
            elif filter_type == 2:
                filt = (cur - up) & 0xFF
            elif filter_type == 3:
                filt = (cur - ((left + up) >> 1)) & 0xFF
            elif filter_type == 4:
                p = left + up - up_left
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - up_left)
                pred = left if (pa <= pb and pa <= pc) else (up if pb <= pc else up_left)
                filt = (cur - pred) & 0xFF
            else:
                raise ValueError(filter_type)
            raw.append(filt)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")


def _bilateral_filter(img: ImageData, radius: int = 2, sigma_s: float = 1.8, sigma_r: float = 0.14) -> ImageData:
    """Reference edge-preserving bilateral filter on RGB floats."""
    w, h, c = img.width, img.height, img.channels
    out = list(img.pixels)
    inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s)
    inv_2r2 = 1.0 / (2.0 * sigma_r * sigma_r)
    px = img.pixels

    for y in range(h):
        for x in range(w):
            ci = (y * w + x) * c
            cr, cg, cb = px[ci], px[ci + 1], px[ci + 2]
            sum_r = sum_g = sum_b = sum_w = 0.0
            for dy in range(-radius, radius + 1):
                ny = max(0, min(h - 1, y + dy))
                for dx in range(-radius, radius + 1):
                    nx = max(0, min(w - 1, x + dx))
                    ni = (ny * w + nx) * c
                    nr, ng, nb = px[ni], px[ni + 1], px[ni + 2]
                    d2_s = float(dx * dx + dy * dy)
                    dr, dg, db = nr - cr, ng - cg, nb - cb
                    d2_r = dr * dr + dg * dg + db * db
                    wt = math.exp(-d2_s * inv_2s2 - d2_r * inv_2r2)
                    sum_r += nr * wt
                    sum_g += ng * wt
                    sum_b += nb * wt
                    sum_w += wt
            out[ci] = sum_r / sum_w
            out[ci + 1] = sum_g / sum_w
            out[ci + 2] = sum_b / sum_w
    return ImageData(w, h, c, img.is_hdr, out)


def _box_blur_3x3(img: ImageData) -> ImageData:
    """Naive uniform 3x3 box blur that softens sharp step edges."""
    w, h, c = img.width, img.height, img.channels
    out = list(img.pixels)
    px = img.pixels
    for y in range(h):
        for x in range(w):
            sr = sg = sb = 0.0
            for dy in (-1, 0, 1):
                ny = max(0, min(h - 1, y + dy))
                for dx in (-1, 0, 1):
                    nx = max(0, min(w - 1, x + dx))
                    ni = (ny * w + nx) * c
                    sr += px[ni]
                    sg += px[ni + 1]
                    sb += px[ni + 2]
            ci = (y * w + x) * c
            out[ci] = sr / 9.0
            out[ci + 1] = sg / 9.0
            out[ci + 2] = sb / 9.0
    return ImageData(w, h, c, img.is_hdr, out)


def _box_blur_5x5(img: ImageData) -> ImageData:
    """Naive uniform 5x5 box blur that destroys sharp step edges."""
    w, h, c = img.width, img.height, img.channels
    out = list(img.pixels)
    px = img.pixels
    for y in range(h):
        for x in range(w):
            sr = sg = sb = 0.0
            for dy in range(-2, 3):
                ny = max(0, min(h - 1, y + dy))
                for dx in range(-2, 3):
                    nx = max(0, min(w - 1, x + dx))
                    ni = (ny * w + nx) * c
                    sr += px[ni]
                    sg += px[ni + 1]
                    sb += px[ni + 2]
            ci = (y * w + x) * c
            out[ci] = sr / 25.0
            out[ci + 1] = sg / 25.0
            out[ci + 2] = sb / 25.0
    return ImageData(w, h, c, img.is_hdr, out)


def run_self_test() -> int:
    """Verify all 5 internal harness contracts without requiring C++ build artifacts."""
    tmp = Path(tempfile.mkdtemp(prefix="rt_e2e_selftest_"))
    try:
        # 1. Image Codec Round-Trips (PNG RGB/RGBA + filters 0..4, PPM P6/P3, PFM PF/Pf)
        w, h = 16, 16
        rgb_pixels: list[float] = []
        rgba_pixels: list[float] = []
        hdr_pixels: list[float] = []
        raw_rgb_bytes = bytearray()
        for y in range(h):
            for x in range(w):
                checker = 0.15 if ((x // 4 + y // 4) % 2 == 0) else 0.0
                r = min(1.0, (x / 15.0) * 0.8 + checker)
                g = min(1.0, (y / 15.0) * 0.8 + (0.15 - checker))
                b = ((x ^ y) & 15) / 15.0
                a = ((x + y) % 16) / 15.0
                rgb_pixels.extend((r, g, b))
                rgba_pixels.extend((r, g, b, a))
                hdr_pixels.extend((r * 4.5, g * 2.25 + 0.1, b * 1.5))
                raw_rgb_bytes.extend((
                    int(round(r * 255.0)),
                    int(round(g * 255.0)),
                    int(round(b * 255.0)),
                ))

        img_rgb = ImageData(w, h, 3, False, rgb_pixels)
        img_rgba = ImageData(w, h, 4, False, rgba_pixels)
        img_hdr = ImageData(w, h, 3, True, hdr_pixels)

        png_rgb_path = tmp / "rgb.png"
        png_rgba_path = tmp / "rgba.png"
        ppm_p6_path = tmp / "img.ppm"
        ppm_p3_path = tmp / "img_p3.ppm"
        pfm_pf_path = tmp / "hdr.pfm"
        pfm_gray_path = tmp / "gray.pfm"

        save_png(png_rgb_path, img_rgb)
        save_png(png_rgba_path, img_rgba)
        save_ppm(ppm_p6_path, img_rgb)
        save_pfm(pfm_pf_path, img_hdr)

        # Write P3 ASCII PPM + Pf grayscale PFM to test those parsers too
        p3_lines = ["P3", f"{w} {h}", "255"]
        for i in range(0, len(raw_rgb_bytes), 3):
            p3_lines.append(f"{raw_rgb_bytes[i]} {raw_rgb_bytes[i+1]} {raw_rgb_bytes[i+2]}")
        ppm_p3_path.write_text("\n".join(p3_lines) + "\n", encoding="ascii")

        pf_header = f"Pf\n{w} {h}\n-1.0\n".encode("ascii")
        pf_body = bytearray()
        for y in range(h - 1, -1, -1):
            for x in range(w):
                pf_body.extend(struct.pack("<f", (y * w + x) * 0.1))
        pfm_gray_path.write_bytes(pf_header + bytes(pf_body))

        assert compute_image_diff(img_rgb, load_image(png_rgb_path))["max_abs_diff"] <= (1.0 / 255.0 + 1e-6)
        rt_rgba = load_png(png_rgba_path)
        assert rt_rgba.channels == 4
        assert compute_image_diff(img_rgba, rt_rgba)["max_abs_diff"] <= (1.0 / 255.0 + 1e-6)
        assert compute_image_diff(img_rgb, load_ppm(ppm_p6_path))["max_abs_diff"] <= (1.0 / 255.0 + 1e-6)
        assert compute_image_diff(img_rgb, load_ppm(ppm_p3_path))["max_abs_diff"] <= (1.0 / 255.0 + 1e-6)
        assert compute_image_diff(img_hdr, load_pfm(pfm_pf_path))["max_abs_diff"] <= 1e-5
        rt_gray = load_pfm(pfm_gray_path)
        assert abs(rt_gray.pixels[0] - 0.0) < 1e-6 and abs(rt_gray.pixels[-1] - ((w * h - 1) * 0.1)) < 1e-5

        for filt in range(5):
            fpath = tmp / f"filt_{filt}.png"
            fpath.write_bytes(_make_png_with_filter(w, h, bytes(raw_rgb_bytes), filt))
            dec = load_png(fpath)
            assert compute_image_diff(img_rgb, dec)["max_abs_diff"] <= (1.0 / 255.0 + 1e-6), f"PNG filter {filt}"

        # P6 CRLF header round-trip (17x13 with \r\n after maxval)
        crlf_w, crlf_h = 17, 13
        crlf_px: list[float] = []
        crlf_bytes = bytearray()
        for y in range(crlf_h):
            for x in range(crlf_w):
                r_b = (x * 13 + y * 7) & 0xFF
                g_b = (x * 5 + y * 19 + 10) & 0xFF
                b_b = (x * 23 + y * 3) & 0xFF
                crlf_bytes.extend((r_b, g_b, b_b))
                crlf_px.extend((r_b / 255.0, g_b / 255.0, b_b / 255.0))
        crlf_img = ImageData(crlf_w, crlf_h, 3, False, crlf_px)
        crlf_ppm = tmp / "crlf_p6.ppm"
        crlf_ppm.write_bytes(f"P6\r\n{crlf_w} {crlf_h}\r\n255\r\n".encode("ascii") + bytes(crlf_bytes))
        assert compute_image_diff(crlf_img, load_ppm(crlf_ppm))["max_abs_diff"] <= 1e-6, "P6 CRLF round-trip"

        # Corrupted PNG chunk CRC32 must raise ValueError
        bad_crc_png = bytearray((tmp / "filt_0.png").read_bytes())
        bad_crc_png[-16] ^= 0xFF  # corrupt IDAT CRC byte (before 12-byte IEND chunk)
        bad_crc_path = tmp / "bad_crc.png"
        bad_crc_path.write_bytes(bytes(bad_crc_png))
        try:
            load_png(bad_crc_path)
            raise AssertionError("Corrupted PNG CRC32 should raise ValueError")
        except ValueError:
            pass

        # PFM with scale=nan or scale=inf must raise ValueError
        for bad_scale in ("nan", "inf", "-inf"):
            bad_pfm = tmp / f"bad_{bad_scale}.pfm"
            bad_pfm.write_bytes(f"PF\n2 2\n{bad_scale}\n".encode("ascii") + b"\x00" * (2 * 2 * 3 * 4))
            try:
                load_pfm(bad_pfm)
                raise AssertionError(f"PFM with scale={bad_scale} should raise ValueError")
            except ValueError:
                pass

        # 2. Non-Uniformity Detection
        black_img = ImageData(w, h, 3, False, [0.0] * (w * h * 3))
        gray_img = ImageData(w, h, 3, False, [0.5] * (w * h * 3))
        nan_img = ImageData(w, h, 3, True, [float("nan")] + [0.3] * (w * h * 3 - 1))
        inf_img = ImageData(w, h, 3, True, [float("inf")] + [0.3] * (w * h * 3 - 1))

        assert not check_non_uniform_image(black_img)[0], "All-black should fail"
        assert not check_non_uniform_image(gray_img)[0], "Flat-gray should fail"
        assert not check_non_uniform_image(nan_img)[0], "NaN should fail"
        assert not check_non_uniform_image(inf_img)[0], "Inf should fail"
        assert check_non_uniform_image(img_rgb)[0], "Gradient+checker should pass"

        # 3. Convergence Math (check_convergence)
        rng = random.Random(42)
        cw, ch = 32, 32
        low_px: list[float] = []
        high_px: list[float] = []
        shifted_px: list[float] = []
        for y in range(ch):
            for x in range(cw):
                base = 0.25 if x < cw // 2 else 0.70
                n = rng.uniform(-0.16, 0.16)
                v_low = max(0.0, min(1.0, base + n))
                v_high = max(0.0, min(1.0, base + n * 0.25))
                v_shift = max(0.0, min(1.0, v_high + 0.25))
                low_px.extend((v_low, v_low, v_low))
                high_px.extend((v_high, v_high, v_high))
                shifted_px.extend((v_shift, v_shift, v_shift))

        low_img = ImageData(cw, ch, 3, False, low_px)
        high_img = ImageData(cw, ch, 3, False, high_px)
        shifted_img = ImageData(cw, ch, 3, False, shifted_px)

        conv_ok, conv_metrics = check_convergence(low_img, high_img)
        assert conv_ok, f"Expected convergence pass, got {conv_metrics}"
        assert not check_convergence(low_img, low_img)[0], "Identical images must fail convergence"
        assert not check_convergence(high_img, low_img)[0], "Reversed convergence must fail"
        assert not check_convergence(low_img, shifted_img)[0], "High mean drift must fail"

        mean_luma = sum(high_img.luma_grid()) / float(cw * ch)
        flat_collapse_img = ImageData(cw, ch, 3, False, [mean_luma] * (cw * ch * 3))
        assert not check_convergence(low_img, flat_collapse_img)[0], "Flat-collapse high_spp must fail convergence"

        # 4. Edge-Preserving Denoiser vs Uniform Box Blur (horiz/vert/diag + subtle step)
        rng2 = random.Random(1337)
        dw, dh = 64, 64

        def make_noisy_step(kind: str, lo: float, hi: float, noise_amp: float) -> ImageData:
            px: list[float] = []
            for y in range(dh):
                for x in range(dw):
                    if kind == "vert":
                        cond = x < dw // 2
                    elif kind == "horiz":
                        cond = y < dh // 2
                    else:
                        cond = (x + y) < dw
                    base = lo if cond else hi
                    v = max(0.0, min(1.0, base + rng2.uniform(-noise_amp, noise_amp)))
                    px.extend((v, v, v))
            return ImageData(dw, dh, 3, False, px)

        bilat_m: dict[str, float] = {}
        box_m: dict[str, float] = {}
        for kind in ("vert", "horiz", "diag"):
            noisy_step = make_noisy_step(kind, 0.20, 0.80, 0.08)
            bilat = _bilateral_filter(noisy_step)
            box3 = _box_blur_3x3(noisy_step)
            box5 = _box_blur_5x5(noisy_step)
            ok_b, bm = check_denoiser_smoothing(noisy_step, bilat)
            ok_3, m3 = check_denoiser_smoothing(noisy_step, box3)
            ok_5, m5 = check_denoiser_smoothing(noisy_step, box5)
            assert ok_b, f"Bilateral filter should pass {kind} edge: {bm}"
            assert not ok_3, f"Uniform 3x3 box blur must fail {kind} edge: {m3}"
            assert not ok_5, f"Uniform 5x5 box blur must fail {kind} edge: {m5}"
            if kind == "vert":
                bilat_m = bm
                box_m = m5

        subtle_noisy = make_noisy_step("vert", 0.48, 0.52, 0.02)
        subtle_bilat = _bilateral_filter(subtle_noisy, radius=2, sigma_s=1.8, sigma_r=0.03)
        subtle_box3 = _box_blur_3x3(subtle_noisy)
        subtle_box5 = _box_blur_5x5(subtle_noisy)
        subtle_flat = ImageData(dw, dh, 3, False, [0.5] * (dw * dh * 3))
        assert check_denoiser_smoothing(subtle_noisy, subtle_bilat)[0], "Subtle edge bilateral should pass"
        assert not check_denoiser_smoothing(subtle_noisy, subtle_box3)[0], "Subtle edge 3x3 box blur must fail"
        assert not check_denoiser_smoothing(subtle_noisy, subtle_box5)[0], "Subtle edge 5x5 box blur must fail"
        assert not check_denoiser_smoothing(subtle_noisy, subtle_flat)[0], "Subtle edge flat collapse must fail"

        # 5. Status Semantics & Discovery/Filtering
        r_pass = TestResult(TestStatus.PASS, "ok")
        r_pend = TestResult(TestStatus.PENDING_TARGET, "pending")
        r_fail = TestResult(TestStatus.FAIL, "fail")
        assert evaluate_exit_code([r_pass, r_pend], strict=False) == 0
        assert evaluate_exit_code([r_pass, r_pend], strict=True) == 1
        assert evaluate_exit_code([r_pass, r_fail], strict=False) == 1
        assert evaluate_exit_code([r_pass, r_pass], strict=True) == 0

        mock_cases = [
            E2ETestCase("M_1", "one", "F1", 1, "alpha", "d", lambda c: r_pass),
            E2ETestCase("M_2", "two", "F5", 2, "beta", "d", lambda c: r_pass),
            E2ETestCase("M_3", "three", "F1", 3, "gamma", "d", lambda c: r_pass, features=("F1", "F11")),
        ]
        assert [c.id for c in filter_tests(mock_cases, tiers=[1])] == ["M_1"]
        assert [c.id for c in filter_tests(mock_cases, features=["f11"])] == ["M_3"]
        assert [c.id for c in filter_tests(mock_cases, suites=["beta"])] == ["M_2"]

        print(
            "[SELF-TEST] PASS: all 5 harness contracts verified "
            f"(PNG/PPM/PFM codecs, non-uniformity, convergence ratio={conv_metrics['noise_reduction_ratio']:.2f}, "
            f"bilateral edge_retention={bilat_m['edge_retention']:.2f} vs box={box_m['edge_retention']:.2f}, "
            "status/filter logic)."
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[SELF-TEST] FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _print_list(cases: list[E2ETestCase]) -> None:
    print(f"Discovered {len(cases)} E2E tests:")
    print(f"{'ID':<12} {'Tier':<5} {'Feature':<8} {'Suite':<18} {'Name'}")
    print("-" * 86)
    by_tier: dict[int, int] = {}
    by_feat: dict[str, int] = {}
    for tc in cases:
        by_tier[tc.tier] = by_tier.get(tc.tier, 0) + 1
        by_feat[tc.feature] = by_feat.get(tc.feature, 0) + 1
        print(f"{tc.id:<12} T{tc.tier:<4} {tc.feature:<8} {tc.suite:<18} {tc.name}")
    print("-" * 86)
    tier_str = ", ".join(f"T{t}={by_tier[t]}" for t in sorted(by_tier))
    feat_str = ", ".join(f"{f}={by_feat[f]}" for f in sorted(by_feat, key=lambda s: int(s[1:])))
    print(f"Totals: {len(cases)} tests | Tiers: {tier_str} | Features: {feat_str}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RealityTransformer Opaque-Box E2E Test Runner",
    )
    parser.add_argument("--tier", action="append", type=int, choices=[1, 2, 3, 4], help="Filter by test tier (1..4)")
    parser.add_argument("--suite", action="append", help="Filter by suite directory name (e.g. foundation)")
    parser.add_argument("--feature", action="append", help="Filter by feature ID (F1..F19)")
    parser.add_argument("--build-dir", type=Path, default=None, help="CMake build directory path")
    parser.add_argument("--binary", type=Path, default=None, help="Explicit path to RealityTransformer executable")
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="Exit 0 when FAIL==0 even if PENDING_TARGET>0 (default unless --strict)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any test reports FAIL or PENDING_TARGET",
    )
    parser.add_argument("--json-report", type=Path, default=None, help="Write structured JSON report to path")
    parser.add_argument("--list", action="store_true", help="List matching tests and exit 0")
    parser.add_argument("--self-test", action="store_true", help="Run internal harness self-test suite")
    parser.add_argument(
        "--gl-backend",
        choices=list(VALID_GL_BACKENDS),
        default="auto",
        help="OpenGL execution backend for Mesa/Xvfb (default: auto -> llvmpipe)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if args.self_test:
        return run_self_test()

    try:
        all_cases = discover_tests()
        selected = filter_tests(all_cases, tiers=args.tier, suites=args.suite, features=args.feature)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Test discovery/filter error: {exc}", file=sys.stderr)
        return 2

    if args.list:
        _print_list(selected)
        return 0

    if not selected:
        print(
            f"[ERROR] No E2E tests matched filters "
            f"(tier={args.tier}, suite={args.suite}, feature={args.feature}).",
            file=sys.stderr,
        )
        return 2

    strict = bool(args.strict)
    repo_root = _find_repo_root()
    probe = probe_build(repo_root, build_dir=args.build_dir, binary_override=args.binary)
    gl_env = probe_gl_environment(gl_backend=args.gl_backend)
    artifacts_dir = Path(tempfile.mkdtemp(prefix="rt_e2e_run_"))

    ctx = TestContext(
        repo_root=repo_root,
        build_dir=probe.build_dir,
        binary_path=probe.binary_path,
        probe=probe,
        gl_env=gl_env,
        artifacts_dir=artifacts_dir,
        gl_backend=args.gl_backend,
    )

    records: list[tuple[E2ETestCase, TestResult]] = []
    try:
        for tc in selected:
            res = tc.run(ctx)
            records.append((tc, res))
            tag = res.status.value
            print(f"[{tag:<14}] {tc.id:<10} (T{tc.tier}/{tc.feature}) {tc.name} — {res.message}")
    finally:
        shutil.rmtree(artifacts_dir, ignore_errors=True)

    results = [r for _, r in records]
    exit_code = evaluate_exit_code(results, strict=strict)

    counts = {
        "pass": sum(1 for r in results if r.status == TestStatus.PASS),
        "fail": sum(1 for r in results if r.status == TestStatus.FAIL),
        "pending_target": sum(1 for r in results if r.status == TestStatus.PENDING_TARGET),
    }
    total_dur = round(sum(r.duration_s for r in results), 4)

    by_tier: dict[str, dict[str, int]] = {}
    by_feature: dict[str, dict[str, int]] = {}
    for tc, res in records:
        tk = str(tc.tier)
        by_tier.setdefault(tk, {"pass": 0, "fail": 0, "pending_target": 0})
        by_tier[tk][res.status.value.lower()] += 1

        fk = tc.feature
        by_feature.setdefault(fk, {"pass": 0, "fail": 0, "pending_target": 0})
        by_feature[fk][res.status.value.lower()] += 1

    print(
        f"\nSummary: total={len(results)}, pass={counts['pass']}, fail={counts['fail']}, "
        f"pending_target={counts['pending_target']}, strict={strict}, exit_code={exit_code}, "
        f"duration_s={total_dur}"
    )

    if args.json_report is not None:
        payload = {
            "schema_version": "1.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "strict": strict,
            "exit_code": exit_code,
            "environment": {
                "repo_root": str(repo_root),
                "build_dir": str(probe.build_dir) if probe.build_dir else None,
                "binary_path": str(probe.binary_path) if probe.binary_path else None,
                "gl_probe": gl_env,
            },
            "summary": {
                "total": len(results),
                "pass": counts["pass"],
                "fail": counts["fail"],
                "pending_target": counts["pending_target"],
                "duration_s": total_dur,
            },
            "by_tier": by_tier,
            "by_feature": by_feature,
            "results": [
                {
                    "id": tc.id,
                    "name": tc.name,
                    "suite": tc.suite,
                    "tier": tc.tier,
                    "feature": tc.feature,
                    "features": list(tc.features),
                    "status": res.status.value,
                    "duration_s": res.duration_s,
                    "message": res.message,
                    "details": res.details,
                }
                for tc, res in records
            ],
        }
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
