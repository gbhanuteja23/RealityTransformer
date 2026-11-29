"""Stage 2 CLI: High-Fidelity Residual Physics Adaptation & Sim-to-Sim Benchmark.

Freezes Stage 1 Nominal World Model (f_base), collects a compact High-Fidelity Jolt dataset
(multi-substep solver, nonlinear aero drag, velocity-dependent friction, terrain tilt,
and domain randomization), trains Residual Adapter (f_hi_fi = f_base + f_res), and
benchmarks Zero-Shot Stage 1 vs. Stage 2 Residual vs. From-Scratch Hi-Fi.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rt_wm.envs.gym_wrapper import RTVectorEnv
from rt_wm.eval.rollout_bench import (
    evaluate_mppi_controller,
    evaluate_open_loop_drift,
    plot_drift_comparison,
    plot_uncertainty_calibration,
)
from rt_wm.eval.snapshot_export import export_ghost_comparison_trajectory
from rt_wm.models.dynamics_ensemble import (
    ProbabilisticDynamicsEnsemble,
    WorldModelTrainConfig,
    train_world_model,
)
from rt_wm.models.onnx_export import export_world_model_onnx
from rt_wm.models.residual_adapter import (
    ResidualPhysicsWorldModel,
    ResidualTrainConfig,
    train_residual_adapter,
)
from rt_wm.rl.mppi import MPPIConfig
from rt_wm.rl.sac import SACAgent, SACConfig, collect_episodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: High-Fidelity Residual World Model Adaptation")
    parser.add_argument("--env", type=str, default="rover_pusher3d", choices=["cartpole3d", "rover_pusher3d"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default="runs/v1_report")
    parser.add_argument("--hifi-transitions", type=int, default=12_000)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--randomize", action="store_true", help="Enable per-episode domain randomization")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    out_dir = Path(args.out) / args.env
    stage1_ckpt = torch.load(out_dir / "stage1_wm_nominal.pt", map_location=device, weights_only=True)

    base_wm = ProbabilisticDynamicsEnsemble(
        obs_dim=int(stage1_ckpt["obs_dim"]),
        act_dim=int(stage1_ckpt["act_dim"]),
        env_name=str(stage1_ckpt["env_name"]),
        ensemble_size=int(stage1_ckpt["ensemble_size"]),
        hidden_dim=int(stage1_ckpt["hidden_dim"]),
        num_layers=3,
    ).to(device)
    base_wm.load_state_dict(stage1_ckpt["state_dict"])
    base_wm.eval()

    sac = SACAgent(base_wm.obs_dim, base_wm.act_dim, SACConfig(), device)
    sac.load(str(out_dir / "sac_nominal.pt"))

    # Collect compact High-Fidelity dataset (~10-15% of Stage 1 budget)
    env_hifi = RTVectorEnv(
        args.env, num_envs=16, num_threads=8, regime="high_fidelity", randomize=args.randomize
    )
    rng = np.random.default_rng(args.seed)

    def mixed_policy(obs: np.ndarray) -> np.ndarray:
        act = sac.select_action(obs, deterministic=False)
        noise = rng.normal(0.0, 0.35, size=act.shape).astype(np.float32)
        return np.clip(act + noise, -1.0, 1.0)

    hifi_ds, _ = collect_episodes(env_hifi, mixed_policy, target_transitions=args.hifi_transitions, seed=args.seed)
    hifi_ds.save_npz(out_dir / "hifi_dataset.npz")
    tr_hi, va_hi = hifi_ds.train_val_split(val_frac=0.25, seed=args.seed)
    print(
        f"[Stage 2] Hi-Fi dataset: {hifi_ds.num_transitions} transitions "
        f"({len(tr_hi.episodes)} train / {len(va_hi.episodes)} val episodes, randomize={args.randomize})"
    )

    # 1. Zero-shot Stage 1 Nominal WM evaluated on High-Fidelity physics
    zero_shot_drift = evaluate_open_loop_drift(base_wm, va_hi, horizons=(1, 5, 10, 25, 40), device=device)

    # 2. Stage 2 Residual-Adapted WM (frozen f_base + trainable f_res)
    res_wm = ResidualPhysicsWorldModel(base_wm, res_hidden_dim=128, res_layers=2).to(device)
    train_residual_adapter(
        res_wm,
        tr_hi,
        va_hi,
        ResidualTrainConfig(epochs=args.epochs, batch_size=128, lr=1e-3, rollout_horizon=6, seed=args.seed),
        device=device,
    )
    residual_drift = evaluate_open_loop_drift(res_wm, va_hi, horizons=(1, 5, 10, 25, 40), device=device)

    # 3. From-Scratch WM trained on the exact same small Hi-Fi budget
    scratch_wm = ProbabilisticDynamicsEnsemble(
        obs_dim=base_wm.obs_dim,
        act_dim=base_wm.act_dim,
        env_name=args.env,
        ensemble_size=5,
        hidden_dim=256,
        num_layers=3,
    ).to(device)
    train_world_model(
        scratch_wm,
        tr_hi,
        va_hi,
        WorldModelTrainConfig(epochs=args.epochs, batch_size=128, lr=1e-3, rollout_horizon=6, seed=args.seed),
        device=device,
    )
    scratch_drift = evaluate_open_loop_drift(scratch_wm, va_hi, horizons=(1, 5, 10, 25, 40), device=device)

    # Compare MPPI control on Hi-Fi physics: Zero-Shot Stage 1 vs Stage 2 Residual-Adapted
    mppi_cfg = MPPIConfig(horizon=20, num_samples=512, num_iters=2, temperature=0.5, noise_sigma=0.45)
    mppi_zero_shot = evaluate_mppi_controller(
        args.env, base_wm, mppi_cfg, device, regime="high_fidelity", randomize=args.randomize, num_episodes=6
    )
    mppi_residual = evaluate_mppi_controller(
        args.env, res_wm, mppi_cfg, device, regime="high_fidelity", randomize=args.randomize, num_episodes=6
    )

    # Save checkpoint, ONNX export, parity fixture (.npz + .bin for C++ rt_infer_verify), and Ghost Snapshot JSON
    torch.save({"state_dict": res_wm.state_dict()}, out_dir / "stage2_wm_residual.pt")
    onnx_name = "rover_hifi_wm.onnx" if args.env == "rover_pusher3d" else f"{args.env}_hifi_wm.onnx"
    onnx_res = export_world_model_onnx(
        res_wm,
        Path(args.out) / onnx_name,
        obs_dim=base_wm.obs_dim,
        act_dim=base_wm.act_dim,
        fixture_path=Path(args.out) / "parity_fixture.npz",
    )

    export_ghost_comparison_trajectory(
        args.env,
        res_wm,
        lambda obs: sac.select_action(obs, deterministic=True),
        out_dir / "ghost_trajectory_hifi.json",
        device=device,
        regime="high_fidelity",
        num_steps=120,
        ghost_reanchor_every=25,
    )

    plot_drift_comparison(
        {
            "Stage 1 Zero-Shot (Nominal WM)": zero_shot_drift,
            "Stage 2 Residual-Adapted WM": residual_drift,
            "From-Scratch Small Hi-Fi WM": scratch_drift,
        },
        f"{args.env} — Stage 2 High-Fidelity Adaptation",
        out_dir / "stage2_hifi_comparison.png",
    )
    plot_uncertainty_calibration(
        residual_drift,
        f"{args.env} — Stage 2 Residual Uncertainty Calibration",
        out_dir / "stage2_calibration.png",
    )

    z25 = zero_shot_drift["horizons"]["25"]["pos_err_m"]
    r25 = residual_drift["horizons"]["25"]["pos_err_m"]
    s25 = scratch_drift["horizons"]["25"]["pos_err_m"]
    reduction_pct = 100.0 * (z25 - r25) / max(z25, 1e-8)

    metrics = {
        "env": args.env,
        "hifi_transitions": hifi_ds.num_transitions,
        "randomize": args.randomize,
        "drift_25step_pos_err_m": {
            "stage1_zero_shot": z25,
            "stage2_residual": r25,
            "from_scratch_small_hifi": s25,
            "residual_reduction_vs_zeroshot_pct": reduction_pct,
        },
        "zero_shot_horizons": zero_shot_drift["horizons"],
        "residual_horizons": residual_drift["horizons"],
        "scratch_horizons": scratch_drift["horizons"],
        "mppi_hifi_zero_shot": mppi_zero_shot,
        "mppi_hifi_residual": mppi_residual,
        "onnx_export": onnx_res,
    }
    (out_dir / "stage2_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
