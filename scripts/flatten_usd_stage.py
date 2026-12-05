#!/usr/bin/env python3
"""Optional helper to flatten composed or binary OpenUSD stages (.usd/.usdc/.usdz)
into a single ASCII #usda 1.0 file compatible with RealityTransformer's rt_usd loader.

Requires Pixar's usd-core (`pip install usd-core`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Flatten a composed/binary OpenUSD stage into a single ASCII .usda file for RealityTransformer."
    )
    parser.add_argument("input_usd", type=Path, help="Input .usd / .usda / .usdc / .usdz stage")
    parser.add_argument("output_usda", type=Path, help="Output flattened .usda path")
    args = parser.parse_args()

    try:
        from pxr import Usd  # type: ignore
    except ImportError:
        print(
            "Error: Pixar OpenUSD Python bindings ('pxr') are not installed.\n"
            "Install with: pip install usd-core",
            file=sys.stderr,
        )
        return 1

    if not args.input_usd.exists():
        print(f"Error: Input stage not found: {args.input_usd}", file=sys.stderr)
        return 1

    stage = Usd.Stage.Open(str(args.input_usd))
    if stage is None:
        print(f"Error: Failed to open OpenUSD stage: {args.input_usd}", file=sys.stderr)
        return 1

    args.output_usda.parent.mkdir(parents=True, exist_ok=True)
    flattened = stage.Flatten()
    if not flattened.Export(str(args.output_usda)):
        print(f"Error: Failed exporting flattened stage to: {args.output_usda}", file=sys.stderr)
        return 1

    print(f"[flatten_usd_stage] Exported flattened ASCII stage -> {args.output_usda}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
