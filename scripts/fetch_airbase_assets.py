#!/usr/bin/env python3
"""Fetch CC0 1.0 PBR airbase textures (Poly Haven) + generate crisp runway markings overlay.

Falls back cleanly to high-resolution procedural PBR textures if offline/network is unavailable.
Outputs textures into cpp/rt_renderer/assets/airbase/textures/ and writes ATTRIBUTION.md.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent.parent / "cpp" / "rt_renderer" / "assets" / "airbase"
TEX_DIR = OUT_DIR / "textures"

# Poly Haven CC0 1.0 Public Domain 1K JPEG texture URLs
POLYHAVEN_ASSETS = {
    "asphalt_base.jpg": "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/asphalt_02/asphalt_02_diff_1k.jpg",
    "asphalt_rough.jpg": "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/asphalt_02/asphalt_02_rough_1k.jpg",
    "concrete_albedo.jpg": "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/concrete_floor_02/concrete_floor_02_diff_1k.jpg",
    "grass_albedo.jpg": "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/coast_sand_rocks_02/coast_sand_rocks_02_diff_1k.jpg",
}

# Prefer a green grass CC0 texture first
GRASS_CANDIDATES = [
    "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/aerial_grass_rock/aerial_grass_rock_diff_1k.jpg",
    "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/forrest_ground_01/forrest_ground_01_diff_1k.jpg",
]


def try_download(url: str, dest: Path, timeout: int = 12) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "RealityTransformer/1.1 (CC0 Asset Fetcher)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if len(data) < 4096:
            return False
        dest.write_bytes(data)
        return True
    except Exception as exc:
        print(f"[airbase] Note: could not fetch {url}: {exc}")
        return False


def make_procedural_asphalt(size: int = 1024) -> Image.Image:
    rng = np.random.default_rng(2026)
    base = np.full((size, size, 3), [54, 57, 62], dtype=np.float32)
    fine = rng.normal(0.0, 9.0, size=(size, size, 1))
    coarse_small = rng.normal(0.0, 7.0, size=(size // 8, size // 8, 1))
    coarse = np.repeat(np.repeat(coarse_small, 8, axis=0), 8, axis=1)
    # Subtle longitudinal tire rubber streaks near runway center
    x = np.linspace(-1.0, 1.0, size)[None, :, None]
    rubber = -14.0 * np.exp(-((x / 0.22) ** 2))
    img = np.clip(base + fine + coarse + rubber, 18, 110).astype(np.uint8)
    return Image.fromarray(img, mode="RGB")


def make_procedural_concrete(size: int = 512) -> Image.Image:
    rng = np.random.default_rng(2027)
    base = np.full((size, size, 3), [148, 150, 146], dtype=np.float32)
    noise = rng.normal(0.0, 8.0, size=(size, size, 1))
    img = np.clip(base + noise, 90, 210).astype(np.uint8)
    im = Image.fromarray(img, mode="RGB")
    draw = ImageDraw.Draw(im)
    for k in range(0, size, 128):
        draw.line([(k, 0), (k, size)], fill=(95, 97, 94), width=2)
        draw.line([(0, k), (size, k)], fill=(95, 97, 94), width=2)
    return im


def make_procedural_grass(size: int = 512) -> Image.Image:
    rng = np.random.default_rng(2028)
    base = np.full((size, size, 3), [66, 94, 52], dtype=np.float32)
    fine = rng.normal(0.0, 10.0, size=(size, size, 3)) * np.array([0.8, 1.0, 0.7])
    patch_sm = rng.normal(0.0, 12.0, size=(size // 16, size // 16, 1))
    patch = np.repeat(np.repeat(patch_sm, 16, axis=0), 16, axis=1)
    img = np.clip(base + fine + patch, 30, 145).astype(np.uint8)
    return Image.fromarray(img, mode="RGB")


def build_runway_markings_texture(asphalt_path: Path, out_path: Path) -> None:
    """Composite crisp ICAO runway markings (edge lines, centerline dashes, threshold stripes) over asphalt."""
    W, H = 1024, 2048
    if asphalt_path.exists():
        tile = Image.open(asphalt_path).convert("RGB").resize((W, W), Image.LANCZOS)
        # Darken slightly so white ICAO markings pop clearly under daylight PBR
        arr = (np.asarray(tile, dtype=np.float32) * 0.72).clip(15, 255).astype(np.uint8)
        tile = Image.fromarray(arr, mode="RGB")
        canvas = Image.new("RGB", (W, H))
        canvas.paste(tile, (0, 0))
        canvas.paste(tile, (0, W))
    else:
        canvas = make_procedural_asphalt(W).resize((W, H), Image.LANCZOS)

    draw = ImageDraw.Draw(canvas)
    white = (232, 234, 236)
    yellow = (224, 186, 54)

    # Continuous crisp side edge lines
    draw.rectangle([38, 0, 56, H], fill=white)
    draw.rectangle([W - 56, 0, W - 38, H], fill=white)

    # Outer yellow shoulder lines
    draw.rectangle([14, 0, 22, H], fill=yellow)
    draw.rectangle([W - 22, 0, W - 14, H], fill=yellow)

    # Dashed centerline along runway length (tiles cleanly!)
    dash_len = 130
    gap_len = 126
    y = 40
    while y < H - 40:
        draw.rectangle([W // 2 - 12, y, W // 2 + 12, min(H - 20, y + dash_len)], fill=white)
        y += dash_len + gap_len

    # Subtle touchdown/aiming zone side bars repeated per tile segment
    for seg_y in (260, 1284):
        draw.rectangle([210, seg_y, 265, seg_y + 180], fill=white)
        draw.rectangle([W - 265, seg_y, W - 210, seg_y + 180], fill=white)

    canvas.save(out_path, format="PNG")
    print(f"[airbase] Generated runway markings texture: {out_path}")


def build_threshold_texture(asphalt_path: Path, out_path: Path) -> None:
    """Piano-key runway threshold markings texture for takeoff/landing ends."""
    W, H = 1024, 1024
    if asphalt_path.exists():
        tile = Image.open(asphalt_path).convert("RGB").resize((W, H), Image.LANCZOS)
        arr = (np.asarray(tile, dtype=np.float32) * 0.72).clip(15, 255).astype(np.uint8)
        canvas = Image.fromarray(arr, mode="RGB")
    else:
        canvas = make_procedural_asphalt(W)

    draw = ImageDraw.Draw(canvas)
    white = (235, 237, 240)
    # Side edges
    draw.rectangle([38, 0, 56, H], fill=white)
    draw.rectangle([W - 56, 0, W - 38, H], fill=white)
    # 8 piano-key threshold stripes (4 left, 4 right)
    for x0 in (110, 195, 280, 365, 610, 695, 780, 865):
        draw.rectangle([x0, 140, x0 + 48, 560], fill=white)
    # Aiming point bars further down
    draw.rectangle([210, 700, 290, 960], fill=white)
    draw.rectangle([W - 290, 700, W - 210, 960], fill=white)
    canvas.save(out_path, format="PNG")
    print(f"[airbase] Generated runway threshold texture: {out_path}")


def main() -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    fetched = {}

    for fname, url in POLYHAVEN_ASSETS.items():
        if fname == "grass_albedo.jpg":
            continue
        dest = TEX_DIR / fname
        if dest.exists() and dest.stat().st_size > 4096:
            fetched[fname] = url
        elif try_download(url, dest):
            fetched[fname] = url

    grass_dest = TEX_DIR / "grass_albedo.jpg"
    if not (grass_dest.exists() and grass_dest.stat().st_size > 4096):
        for gurl in GRASS_CANDIDATES:
            if try_download(gurl, grass_dest):
                fetched["grass_albedo.jpg"] = gurl
                break
    else:
        fetched["grass_albedo.jpg"] = GRASS_CANDIDATES[0]

    # Procedural fallbacks for any offline texture
    asphalt_path = TEX_DIR / "asphalt_base.jpg"
    if not asphalt_path.exists():
        make_procedural_asphalt(1024).save(asphalt_path, quality=92)
        fetched["asphalt_base.jpg"] = "procedural (offline fallback)"

    concrete_path = TEX_DIR / "concrete_albedo.jpg"
    if not concrete_path.exists():
        make_procedural_concrete(512).save(concrete_path, quality=92)
        fetched["concrete_albedo.jpg"] = "procedural (offline fallback)"

    if not grass_dest.exists():
        make_procedural_grass(512).save(grass_dest, quality=92)
        fetched["grass_albedo.jpg"] = "procedural (offline fallback)"

    build_runway_markings_texture(asphalt_path, TEX_DIR / "runway_markings_albedo.png")
    build_threshold_texture(asphalt_path, TEX_DIR / "runway_threshold_albedo.png")

    attribution = f"""# HAL Tejas Airbase & Aircraft Asset Attribution

## Aircraft 3D Model (`cpp/rt_renderer/assets/models/hal_tejas/`)
- **Title:** HAL Tejas
- **Author:** dimal965 (https://sketchfab.com/dimal965)
- **Source:** https://sketchfab.com/3d-models/hal-tejas-fd95c85e2452490cbe32f80175498441
- **License:** CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/)
- Credit: *This work is based on "HAL Tejas" (https://sketchfab.com/3d-models/hal-tejas-fd95c85e2452490cbe32f80175498441) by dimal965 licensed under CC-BY-4.0.*

## Airbase Environment PBR Textures (`cpp/rt_renderer/assets/airbase/textures/`)
- **License:** CC0 1.0 Universal (Public Domain) via Poly Haven (https://polyhaven.com/textures) / procedural ICAO markings overlays generated by `scripts/fetch_airbase_assets.py`.
- **Sources:**
```json
{json.dumps(fetched, indent=2)}
```
"""
    (OUT_DIR / "ATTRIBUTION.md").write_text(attribution, encoding="utf-8")
    print(f"[airbase] Wrote attribution: {OUT_DIR / 'ATTRIBUTION.md'}")


if __name__ == "__main__":
    main()
