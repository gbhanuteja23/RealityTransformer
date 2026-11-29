"""Pure Python 3.10 stdlib image codecs (PNG, PPM, PFM) and rendering verification metrics."""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ImageData:
    width: int
    height: int
    channels: int
    is_hdr: bool
    pixels: list[float]

    def __post_init__(self) -> None:
        expected = self.width * self.height * self.channels
        if len(self.pixels) != expected:
            raise ValueError(
                f"ImageData pixel length mismatch: got {len(self.pixels)}, expected {expected} "
                f"({self.width}x{self.height}x{self.channels})"
            )

    def luma_grid(self) -> list[float]:
        """Compute per-pixel Rec.709 luminance in row-major top-to-bottom order."""
        out = [0.0] * (self.width * self.height)
        c = self.channels
        px = self.pixels
        for i in range(self.width * self.height):
            base = i * c
            r = px[base]
            g = px[base + 1] if c >= 2 else r
            b = px[base + 2] if c >= 3 else r
            out[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b
        return out


# ---------------------------------------------------------------------------
# PNG Codec (8-bit RGB/RGBA + Grayscale/GA expansion, all 5 PNG filters)
# ---------------------------------------------------------------------------

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def save_png(path: Path, img: ImageData) -> None:
    """Write 8-bit RGB (channels=3) or RGBA (channels=4) PNG using stdlib zlib."""
    if img.channels not in (3, 4):
        raise ValueError(f"save_png requires 3 or 4 channels, got {img.channels}")
    color_type = 2 if img.channels == 3 else 6
    ihdr = struct.pack(">IIBBBBB", img.width, img.height, 8, color_type, 0, 0, 0)

    raw_rows = bytearray()
    row_stride = img.width * img.channels
    px = img.pixels
    for y in range(img.height):
        raw_rows.append(0)  # Filter type 0 (None)
        row_start = y * row_stride
        for i in range(row_stride):
            v = px[row_start + i]
            if not math.isfinite(v):
                v = 0.0
            q = int(round(max(0.0, min(1.0, v)) * 255.0))
            raw_rows.append(q)

    compressed = zlib.compress(bytes(raw_rows), level=6)
    blob = _PNG_SIGNATURE + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", compressed) + _png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)


def load_png(path: Path) -> ImageData:
    """Read 8-bit PNG (RGB/RGBA/Grayscale/Grayscale+Alpha) using stdlib zlib."""
    data = path.read_bytes()
    if len(data) < 8 or data[:8] != _PNG_SIGNATURE:
        raise ValueError(f"Invalid PNG signature in {path}")

    pos = 8
    width = height = bit_depth = color_type = interlace = -1
    idat_parts: list[bytes] = []

    while pos + 8 <= len(data):
        length, tag = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(data):
            raise ValueError(f"Truncated PNG chunk {tag!r} in {path}")
        payload = data[pos : pos + length]
        expected_crc = struct.unpack(">I", data[pos + length : pos + length + 4])[0]
        actual_crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(
                f"PNG chunk {tag!r} CRC32 mismatch in {path}: "
                f"expected 0x{expected_crc:08X}, got 0x{actual_crc:08X}"
            )
        pos += length + 4

        if tag == b"IHDR":
            if len(payload) != 13:
                raise ValueError(f"Invalid IHDR chunk length {len(payload)} in {path}")
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", payload)
            if comp != 0 or filt != 0 or interlace != 0:
                raise ValueError(f"Unsupported PNG compression/filter/interlace in {path}")
            if bit_depth != 8:
                raise ValueError(f"Unsupported PNG bit depth {bit_depth} (expected 8) in {path}")
        elif tag == b"IDAT":
            idat_parts.append(payload)
        elif tag == b"IEND":
            break

    if width <= 0 or height <= 0 or not idat_parts:
        raise ValueError(f"Missing IHDR or IDAT in {path}")

    src_channels_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if color_type not in src_channels_map:
        raise ValueError(f"Unsupported PNG color type {color_type} in {path}")
    src_ch = src_channels_map[color_type]
    bpp = src_ch
    stride = width * bpp

    raw = zlib.decompress(b"".join(idat_parts))
    expected_len = height * (1 + stride)
    if len(raw) != expected_len:
        raise ValueError(f"Decompressed PNG size mismatch in {path}: got {len(raw)}, expected {expected_len}")

    recon = bytearray(height * stride)
    for y in range(height):
        in_off = y * (1 + stride)
        ftype = raw[in_off]
        out_off = y * stride
        prev_off = (y - 1) * stride
        for x in range(stride):
            val = raw[in_off + 1 + x]
            left = recon[out_off + x - bpp] if x >= bpp else 0
            up = recon[prev_off + x] if y > 0 else 0
            up_left = recon[prev_off + x - bpp] if (y > 0 and x >= bpp) else 0
            if ftype == 0:
                p = val
            elif ftype == 1:
                p = (val + left) & 0xFF
            elif ftype == 2:
                p = (val + up) & 0xFF
            elif ftype == 3:
                p = (val + ((left + up) >> 1)) & 0xFF
            elif ftype == 4:
                p = (val + _paeth_predictor(left, up, up_left)) & 0xFF
            else:
                raise ValueError(f"Unsupported PNG scanline filter {ftype} in {path}")
            recon[out_off + x] = p

    inv255 = 1.0 / 255.0
    if src_ch in (3, 4):
        pixels = [b * inv255 for b in recon]
        out_ch = src_ch
    elif src_ch == 1:
        pixels = []
        for b in recon:
            v = b * inv255
            pixels.extend((v, v, v))
        out_ch = 3
    else:  # src_ch == 2 (Grayscale + Alpha)
        pixels = []
        for i in range(0, len(recon), 2):
            v = recon[i] * inv255
            a = recon[i + 1] * inv255
            pixels.extend((v, v, v, a))
        out_ch = 4

    return ImageData(width=width, height=height, channels=out_ch, is_hdr=False, pixels=pixels)


# ---------------------------------------------------------------------------
# PPM Codec (P6 binary & P3 ASCII)
# ---------------------------------------------------------------------------


def _read_ppm_header_tokens(data: bytes) -> tuple[list[bytes], int]:
    tokens: list[bytes] = []
    pos = 0
    n = len(data)
    while len(tokens) < 4 and pos < n:
        b = data[pos : pos + 1]
        if b in (b" ", b"\t", b"\r", b"\n"):
            pos += 1
            continue
        if b == b"#":
            nl = data.find(b"\n", pos)
            pos = n if nl == -1 else nl + 1
            continue
        start = pos
        while pos < n and data[pos : pos + 1] not in (b" ", b"\t", b"\r", b"\n", b"#"):
            pos += 1
        tokens.append(data[start:pos])
    if len(tokens) < 4:
        raise ValueError("Truncated PPM header")
    # Consume single whitespace delimiter sequence after maxval for P6 (handling \r\n)
    if pos + 1 < n and data[pos : pos + 2] == b"\r\n":
        pos += 2
    elif pos < n and data[pos : pos + 1] in (b" ", b"\t", b"\r", b"\n"):
        pos += 1
    return tokens, pos


def save_ppm(path: Path, img: ImageData) -> None:
    """Save image as P6 binary RGB PPM."""
    header = f"P6\n{img.width} {img.height}\n255\n".encode("ascii")
    out = bytearray(header)
    c = img.channels
    px = img.pixels
    for i in range(img.width * img.height):
        base = i * c
        for ch in range(3):
            v = px[base + ch] if ch < c else px[base]
            if not math.isfinite(v):
                v = 0.0
            out.append(int(round(max(0.0, min(1.0, v)) * 255.0)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


def load_ppm(path: Path) -> ImageData:
    """Load P6 binary or P3 ASCII PPM."""
    data = path.read_bytes()
    tokens, data_offset = _read_ppm_header_tokens(data)
    magic = tokens[0].decode("ascii")
    width = int(tokens[1])
    height = int(tokens[2])
    maxval = int(tokens[3])
    if magic not in ("P6", "P3") or width <= 0 or height <= 0 or maxval <= 0:
        raise ValueError(f"Unsupported PPM header {tokens!r} in {path}")

    inv_max = 1.0 / float(maxval)
    total_vals = width * height * 3

    if magic == "P6":
        if maxval < 256:
            body = data[data_offset : data_offset + total_vals]
            if len(body) != total_vals:
                raise ValueError(f"Truncated P6 body in {path}")
            pixels = [b * inv_max for b in body]
        else:
            body = data[data_offset : data_offset + total_vals * 2]
            if len(body) != total_vals * 2:
                raise ValueError(f"Truncated 16-bit P6 body in {path}")
            pixels = [struct.unpack(">H", body[i : i + 2])[0] * inv_max for i in range(0, len(body), 2)]
    else:
        body_text = data[data_offset:].decode("ascii", errors="replace")
        cleaned_lines = [ln.split("#", 1)[0] for ln in body_text.splitlines()]
        parts = " ".join(cleaned_lines).split()
        if len(parts) < total_vals:
            raise ValueError(f"Truncated P3 body in {path}")
        pixels = [int(parts[i]) * inv_max for i in range(total_vals)]

    return ImageData(width=width, height=height, channels=3, is_hdr=False, pixels=pixels)


# ---------------------------------------------------------------------------
# PFM Codec (PF RGB & Pf Grayscale float32 HDR, bottom-to-top rows)
# ---------------------------------------------------------------------------


def save_pfm(path: Path, img: ImageData) -> None:
    """Save HDR float32 image as little-endian PF PFM (rows stored bottom-to-top)."""
    header = f"PF\n{img.width} {img.height}\n-1.0\n".encode("ascii")
    out = bytearray(header)
    c = img.channels
    px = img.pixels
    for y in range(img.height - 1, -1, -1):
        row_base = y * img.width * c
        for x in range(img.width):
            p = row_base + x * c
            r = px[p]
            g = px[p + 1] if c >= 2 else r
            b = px[p + 2] if c >= 3 else r
            out.extend(struct.pack("<fff", r, g, b))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


def load_pfm(path: Path) -> ImageData:
    """Load PF (RGB) or Pf (grayscale) float32 PFM (converts bottom-to-top to top-to-bottom)."""
    data = path.read_bytes()
    lines: list[bytes] = []
    pos = 0
    for _ in range(3):
        nl = data.find(b"\n", pos)
        if nl == -1:
            raise ValueError(f"Invalid PFM header in {path}")
        lines.append(data[pos:nl].strip())
        pos = nl + 1

    magic = lines[0].decode("ascii")
    if magic not in ("PF", "Pf"):
        raise ValueError(f"Invalid PFM magic {magic!r} in {path}")
    dim_parts = lines[1].decode("ascii").split()
    if len(dim_parts) != 2:
        raise ValueError(f"Invalid PFM dimensions {lines[1]!r} in {path}")
    width, height = int(dim_parts[0]), int(dim_parts[1])
    scale = float(lines[2].decode("ascii"))
    if width <= 0 or height <= 0 or not math.isfinite(scale) or scale == 0.0:
        raise ValueError(f"Invalid PFM metadata in {path}")

    endian = "<" if scale < 0.0 else ">"
    abs_scale = abs(scale)
    src_ch = 3 if magic == "PF" else 1
    row_floats = width * src_ch
    expected_bytes = height * row_floats * 4
    body = data[pos : pos + expected_bytes]
    if len(body) != expected_bytes:
        raise ValueError(f"Truncated PFM data in {path}: got {len(body)}, expected {expected_bytes}")

    fmt = f"{endian}{row_floats}f"
    pixels = [0.0] * (width * height * 3)
    for src_y in range(height):
        dst_y = height - 1 - src_y
        row_bytes = body[src_y * row_floats * 4 : (src_y + 1) * row_floats * 4]
        vals = struct.unpack(fmt, row_bytes)
        dst_row_base = dst_y * width * 3
        if src_ch == 3:
            for x in range(width):
                pixels[dst_row_base + x * 3] = vals[x * 3] * abs_scale
                pixels[dst_row_base + x * 3 + 1] = vals[x * 3 + 1] * abs_scale
                pixels[dst_row_base + x * 3 + 2] = vals[x * 3 + 2] * abs_scale
        else:
            for x in range(width):
                v = vals[x] * abs_scale
                pixels[dst_row_base + x * 3] = v
                pixels[dst_row_base + x * 3 + 1] = v
                pixels[dst_row_base + x * 3 + 2] = v

    return ImageData(width=width, height=height, channels=3, is_hdr=True, pixels=pixels)


def load_image(path: Path) -> ImageData:
    """Load PNG, PPM, or PFM automatically by magic bytes or extension."""
    raw_head = path.read_bytes()[:8]
    if raw_head.startswith(_PNG_SIGNATURE):
        return load_png(path)
    if raw_head.startswith((b"P6", b"P3")):
        return load_ppm(path)
    if raw_head.startswith((b"PF", b"Pf")):
        return load_pfm(path)
    ext = path.suffix.lower()
    if ext == ".png":
        return load_png(path)
    if ext == ".ppm":
        return load_ppm(path)
    if ext == ".pfm":
        return load_pfm(path)
    raise ValueError(f"Unsupported image format for {path}")


# ---------------------------------------------------------------------------
# Image Statistics, Non-Uniformity, Convergence & Denoiser Edge Verification
# ---------------------------------------------------------------------------


def _spatial_noise_energy(luma: list[float], width: int, height: int) -> float:
    if width < 3 or height < 3:
        return 0.0
    total = 0.0
    count = 0
    for y in range(1, height - 1):
        row = y * width
        for x in range(1, width - 1):
            idx = row + x
            lap = 4.0 * luma[idx] - luma[idx - 1] - luma[idx + 1] - luma[idx - width] - luma[idx + width]
            total += lap * lap
            count += 1
    return total / float(max(count, 1))


def compute_image_stats(img: ImageData) -> dict[str, float]:
    """Compute luminance statistics, validity counters, and spatial noise energy."""
    nan_count = 0
    inf_count = 0
    for v in img.pixels:
        if math.isnan(v):
            nan_count += 1
        elif math.isinf(v):
            inf_count += 1

    luma = img.luma_grid()
    finite_luma = [v for v in luma if math.isfinite(v)]
    n = len(finite_luma)
    if n == 0:
        return {
            "mean_luma": 0.0,
            "std_luma": 0.0,
            "min_luma": 0.0,
            "max_luma": 0.0,
            "dynamic_range": 0.0,
            "non_black_fraction": 0.0,
            "clipped_white_fraction": 0.0,
            "nan_count": float(nan_count),
            "inf_count": float(inf_count),
            "spatial_noise_energy": 0.0,
        }

    mean_l = sum(finite_luma) / float(n)
    var_l = sum((v - mean_l) ** 2 for v in finite_luma) / float(n)
    std_l = math.sqrt(var_l)
    min_l = min(finite_luma)
    max_l = max(finite_luma)
    non_black = sum(1 for v in finite_luma if v > 1e-4) / float(n)
    clipped = sum(1 for v in finite_luma if v >= 0.999) / float(n)
    sanitized_luma = [v if math.isfinite(v) else 0.0 for v in luma]
    noise = _spatial_noise_energy(sanitized_luma, img.width, img.height)

    return {
        "mean_luma": mean_l,
        "std_luma": std_l,
        "min_luma": min_l,
        "max_luma": max_l,
        "dynamic_range": max_l - min_l,
        "non_black_fraction": non_black,
        "clipped_white_fraction": clipped,
        "nan_count": float(nan_count),
        "inf_count": float(inf_count),
        "spatial_noise_energy": noise,
    }


def check_non_uniform_image(
    img: ImageData,
    min_std: float = 0.01,
    min_non_black_frac: float = 0.02,
) -> tuple[bool, dict[str, float]]:
    """Fail on all-black, all-white, constant flat-color, or NaN/Inf images."""
    stats = compute_image_stats(img)
    ok = (
        stats["nan_count"] == 0.0
        and stats["inf_count"] == 0.0
        and stats["std_luma"] >= min_std
        and stats["non_black_fraction"] >= min_non_black_frac
        and stats["dynamic_range"] >= min_std
    )
    return ok, stats


def compute_image_diff(img_a: ImageData, img_b: ImageData) -> dict[str, float]:
    """Compute MAE, RMSE, PSNR, max abs diff, and changed pixel fraction."""
    if img_a.width != img_b.width or img_a.height != img_b.height:
        raise ValueError(
            f"Image dimension mismatch: ({img_a.width}x{img_a.height}) vs ({img_b.width}x{img_b.height})"
        )
    total_px = img_a.width * img_a.height
    ca = img_a.channels
    cb = img_b.channels
    pa = img_a.pixels
    pb = img_b.pixels

    sum_abs = 0.0
    sum_sq = 0.0
    max_abs = 0.0
    changed_px = 0
    thresh = 1.0 / 255.0

    for i in range(total_px):
        ia = i * ca
        ib = i * cb
        px_max = 0.0
        for ch in range(3):
            va = pa[ia + ch] if ch < ca else pa[ia]
            vb = pb[ib + ch] if ch < cb else pb[ib]
            d = abs(va - vb)
            sum_abs += d
            sum_sq += d * d
            if d > max_abs:
                max_abs = d
            if d > px_max:
                px_max = d
        if px_max > thresh:
            changed_px += 1

    denom = float(max(total_px * 3, 1))
    mae = sum_abs / denom
    rmse = math.sqrt(sum_sq / denom)
    psnr = 99.0 if rmse <= 1e-12 else (20.0 * math.log10(1.0 / rmse))
    return {
        "mae": mae,
        "rmse": rmse,
        "psnr": psnr,
        "max_abs_diff": max_abs,
        "fraction_changed": changed_px / float(max(total_px, 1)),
    }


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
    if denom <= 1e-12:
        return 0.0
    return num / denom


def check_convergence(
    low_spp: ImageData,
    high_spp: ImageData,
    max_mean_drift: float = 0.08,
    min_noise_reduction_ratio: float = 1.15,
) -> tuple[bool, dict[str, float]]:
    """Verify progressive path-tracing noise drops monotonically with stable mean luma."""
    if low_spp.width != high_spp.width or low_spp.height != high_spp.height:
        raise ValueError("Convergence check requires matching image dimensions")

    s_low = compute_image_stats(low_spp)
    s_high = compute_image_stats(high_spp)
    if (
        s_low["nan_count"] > 0
        or s_low["inf_count"] > 0
        or s_high["nan_count"] > 0
        or s_high["inf_count"] > 0
    ):
        return False, {"error_nan_inf": 1.0}

    high_non_uniform, _ = check_non_uniform_image(high_spp)
    l_low = _box3x3(low_spp.luma_grid(), low_spp.width, low_spp.height)
    l_high = _box3x3(high_spp.luma_grid(), high_spp.width, high_spp.height)
    struct_corr = _pearson_corr(l_low, l_high)

    noise_low = s_low["spatial_noise_energy"]
    noise_high = s_high["spatial_noise_energy"]
    ratio = noise_low / max(noise_high, 1e-12)
    mean_drift = abs(s_high["mean_luma"] - s_low["mean_luma"])

    ok = (
        noise_low > 0.0
        and high_non_uniform
        and struct_corr >= 0.20
        and ratio >= min_noise_reduction_ratio
        and mean_drift <= max_mean_drift
    )
    metrics = {
        "noise_low": noise_low,
        "noise_high": noise_high,
        "noise_reduction_ratio": ratio,
        "mean_drift": mean_drift,
        "high_non_uniform": 1.0 if high_non_uniform else 0.0,
        "struct_corr": struct_corr,
    }
    return ok, metrics


def check_convergence_against_ref(
    test_img: ImageData,
    ref_img: ImageData,
    max_rmse: float = 0.05,
) -> tuple[bool, dict[str, float]]:
    diff = compute_image_diff(test_img, ref_img)
    return diff["rmse"] <= max_rmse, diff


def _box3x3(grid: list[float], width: int, height: int) -> list[float]:
    out = list(grid)
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            acc = 0.0
            for dy in (-1, 0, 1):
                row = (y + dy) * width
                for dx in (-1, 0, 1):
                    acc += grid[row + x + dx]
            out[y * width + x] = acc / 9.0
    return out


def _sobel_mag(grid: list[float], width: int, height: int) -> list[float]:
    grad = [0.0] * (width * height)
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            tl = grid[(y - 1) * width + (x - 1)]
            tc = grid[(y - 1) * width + x]
            tr = grid[(y - 1) * width + (x + 1)]
            ml = grid[y * width + (x - 1)]
            mr = grid[y * width + (x + 1)]
            bl = grid[(y + 1) * width + (x - 1)]
            bc = grid[(y + 1) * width + x]
            br = grid[(y + 1) * width + (x + 1)]
            gx = (-tl + tr - 2.0 * ml + 2.0 * mr - bl + br) * 0.25
            gy = (-tl - 2.0 * tc - tr + bl + 2.0 * bc + br) * 0.25
            grad[y * width + x] = math.hypot(gx, gy)
    return grad


def _local_var3x3(grid: list[float], x: int, y: int, width: int) -> float:
    vals = []
    for dy in (-1, 0, 1):
        row = (y + dy) * width
        for dx in (-1, 0, 1):
            vals.append(grid[row + x + dx])
    mean = sum(vals) / 9.0
    return sum((v - mean) ** 2 for v in vals) / 9.0


def check_denoiser_smoothing(
    noisy: ImageData,
    denoised: ImageData,
    min_flat_var_reduction: float = 1.5,
    min_edge_retention: float = 0.75,
) -> tuple[bool, dict[str, float]]:
    """Verify flat-region variance drops while strong step edges remain sharp."""
    if noisy.width != denoised.width or noisy.height != denoised.height:
        raise ValueError("Denoiser check requires matching image dimensions")
    w, h = noisy.width, noisy.height
    if w < 5 or h < 5:
        raise ValueError("Denoiser check requires image >= 5x5")

    l_noisy = noisy.luma_grid()
    l_den = denoised.luma_grid()
    if any(not math.isfinite(v) for v in l_noisy) or any(not math.isfinite(v) for v in l_den):
        return False, {"error_nan_inf": 1.0}

    non_uniform_den, stats_den = check_non_uniform_image(denoised)
    if not non_uniform_den:
        return False, {
            "error_uniform_denoised": 1.0,
            "std_luma_denoised": stats_den["std_luma"],
        }

    # Pre-smooth noisy luma slightly so structural edges stand out over pixel noise.
    pre_smooth = _box3x3(l_noisy, w, h)
    g_struct = _sobel_mag(pre_smooth, w, h)

    interior_g = [g_struct[y * w + x] for y in range(2, h - 2) for x in range(2, w - 2)]
    max_g = max(interior_g) if interior_g else 0.0
    if max_g <= 1e-4:
        return False, {"error_no_edges": 1.0, "max_struct_grad": max_g}

    g_noisy = _sobel_mag(l_noisy, w, h)
    g_den = _sobel_mag(l_den, w, h)

    flat_var_noisy: list[float] = []
    flat_var_den: list[float] = []
    edge_g_noisy: list[float] = []
    edge_g_den: list[float] = []

    edge_thresh = 0.70 * max_g
    flat_thresh = 0.10 * max_g

    for y in range(2, h - 2):
        for x in range(2, w - 2):
            idx = y * w + x
            gs = g_struct[idx]
            if gs >= edge_thresh:
                edge_g_noisy.append(g_noisy[idx])
                edge_g_den.append(g_den[idx])
            elif gs <= flat_thresh:
                flat_var_noisy.append(_local_var3x3(l_noisy, x, y, w))
                flat_var_den.append(_local_var3x3(l_den, x, y, w))

    if not flat_var_noisy:
        return False, {"error_no_flat_pixels": 1.0}
    if not edge_g_noisy:
        return False, {"error_no_edges": 1.0}

    mean_var_noisy = sum(flat_var_noisy) / float(len(flat_var_noisy))
    mean_var_den = sum(flat_var_den) / float(len(flat_var_den))
    flat_var_reduction = mean_var_noisy / max(mean_var_den, 1e-12)

    mean_edge_noisy = sum(edge_g_noisy) / float(len(edge_g_noisy))
    mean_edge_den = sum(edge_g_den) / float(len(edge_g_den))
    if mean_edge_noisy <= 1e-12:
        return False, {"error_zero_edge_gradient": 1.0}
    edge_retention = mean_edge_den / mean_edge_noisy

    ok = (
        mean_var_noisy > 0.0
        and flat_var_reduction >= min_flat_var_reduction
        and edge_retention >= min_edge_retention
    )
    metrics = {
        "flat_var_noisy": mean_var_noisy,
        "flat_var_denoised": mean_var_den,
        "flat_var_reduction": flat_var_reduction,
        "edge_retention": edge_retention,
        "flat_pixel_count": float(len(flat_var_noisy)),
        "edge_pixel_count": float(len(edge_g_noisy)),
    }
    return ok, metrics
