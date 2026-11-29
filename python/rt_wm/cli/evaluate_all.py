"""Aggregate Stage 1 & Stage 2 metrics into a unified markdown summary report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate v1.0 World Model evaluation report")
    parser.add_argument("--out", type=str, default="runs/v1_report")
    args = parser.parse_args()

    root = Path(args.out)
    lines = ["# RealityTransformer v1.0 Evaluation Summary\n"]

    for env_name in ["cartpole3d", "rover_pusher3d"]:
        env_dir = root / env_name
        s1_path = env_dir / "stage1_metrics.json"
        s2_path = env_dir / "stage2_metrics.json"
        if not s1_path.exists():
            continue

        s1 = json.loads(s1_path.read_text(encoding="utf-8"))
        lines.append(f"## {env_name}\n")
        lines.append(f"- **Device:** `{s1['device']}` | **Peak VRAM:** `{s1['peak_vram_mb']:.1f} MiB`")
        lines.append(f"- **Stage 1 Dataset:** `{s1['num_transitions']}` transitions")
        lines.append(
            f"- **Stage 1 Nominal Control Return:** SAC = `{s1['sac_nominal_eval']['mean_return']:.2f}` | "
            f"MPPI (World Model) = `{s1['mppi_nominal_eval']['mean_return']:.2f}`"
        )
        h25 = s1["open_loop_horizons"]["25"]
        lines.append(
            f"- **Stage 1 25-Step Open-Loop Drift:** pos_err = `{h25['pos_err_m']:.4f} m`, "
            f"RMSE = `{h25['rmse']:.4f}`, uncertainty-error r = `{s1['uncertainty_error_corr']:.3f}`"
        )
        lines.append(f"- **Stage 1 ONNX Max Abs Diff:** `{s1['onnx_max_abs_diff']:.2e}`")

        if s2_path.exists():
            s2 = json.loads(s2_path.read_text(encoding="utf-8"))
            d25 = s2["drift_25step_pos_err_m"]
            lines.append(
                f"- **Stage 2 Hi-Fi 25-Step Position Drift (m):** "
                f"Zero-Shot = `{d25['stage1_zero_shot']:.4f} m` -> "
                f"Residual-Adapted = `{d25['stage2_residual']:.4f} m` "
                f"(**-{d25['residual_reduction_vs_zeroshot_pct']:.1f}%**) | "
                f"From-Scratch Small Hi-Fi = `{d25['from_scratch_small_hifi']:.4f} m`"
            )
            lines.append(
                f"- **Stage 2 Hi-Fi MPPI Return:** Zero-Shot = `{s2['mppi_hifi_zero_shot']['mean_return']:.2f}` -> "
                f"Residual-Adapted = `{s2['mppi_hifi_residual']['mean_return']:.2f}`"
            )
            lines.append(f"- **Stage 2 ONNX Max Abs Diff:** `{s2['onnx_export']['max_abs_diff']:.2e}`")
        lines.append("")

    report_path = root / "summary.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
