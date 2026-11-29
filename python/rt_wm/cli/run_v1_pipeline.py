"""Single-process end-to-end v1.0 pipeline runner (avoids repeated torch import overhead on WSL2 NTFS)."""

from __future__ import annotations

import argparse
import sys

from rt_wm.cli import adapt_stage2_hifi, collect_and_train_stage1, evaluate_all


def _run_with_argv(fn, argv: list[str]) -> None:
    old = sys.argv
    try:
        sys.argv = argv
        fn()
    finally:
        sys.argv = old


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full RealityTransformer v1.0 training & evaluation pipeline")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out", type=str, default="runs/v1_report")
    parser.add_argument("--randomize-hifi", action="store_true")
    args = parser.parse_args()

    print("=== [1/4] Stage 1: CartPole3D (Nominal SAC + World Model + MPPI) ===", flush=True)
    _run_with_argv(
        collect_and_train_stage1.main,
        [
            "collect_and_train_stage1",
            "--env", "cartpole3d",
            "--device", args.device,
            "--out", args.out,
            "--sac-steps", "45000",
            "--wm-epochs", "45",
        ],
    )

    print("\n=== [2/4] Stage 1: RoverPusher3D (Nominal SAC + World Model + MPPI) ===", flush=True)
    _run_with_argv(
        collect_and_train_stage1.main,
        [
            "collect_and_train_stage1",
            "--env", "rover_pusher3d",
            "--device", args.device,
            "--out", args.out,
            "--sac-steps", "80000",
            "--wm-epochs", "50",
        ],
    )

    print("\n=== [3/4] Stage 2: RoverPusher3D High-Fidelity Residual Adaptation ===", flush=True)
    s2_argv = [
        "adapt_stage2_hifi",
        "--env", "rover_pusher3d",
        "--device", args.device,
        "--out", args.out,
        "--hifi-transitions", "12000",
        "--epochs", "55",
    ]
    if args.randomize_hifi:
        s2_argv.append("--randomize")
    _run_with_argv(adapt_stage2_hifi.main, s2_argv)

    print("\n=== [4/4] Aggregating Unified v1.0 Report ===", flush=True)
    _run_with_argv(evaluate_all.main, ["evaluate_all", "--out", args.out])


if __name__ == "__main__":
    main()
