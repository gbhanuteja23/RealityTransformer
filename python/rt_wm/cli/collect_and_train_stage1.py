"""Stage 1 CLI: Train SAC baseline, collect diverse Nominal rollouts, train Probabilistic World Model & evaluate MPPI."""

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
    evaluate_sac_policy,
    plot_drift_comparison,
    plot_uncertainty_calibration,
)
from rt_wm.models.dynamics_ensemble import (
    ProbabilisticDynamicsEnsemble,
    WorldModelTrainConfig,
    train_world_model,
)
from rt_wm.models.onnx_export import export_world_model_onnx
from rt_wm.rl.mppi import MPPIConfig
from rt_wm.rl.sac import SACConfig, collect_episodes, train_sac_and_collect


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Nominal SAC + Probabilistic World Model + MPPI")
    parser.add_argument("--env", type=str, default="cartpole3d", choices=["cartpole3d", "rover_pusher3d"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default="runs/v1_report")
    parser.add_argument("--sac-steps", type=int, default=0, help="Override SAC steps (0 = smart env default)")
    parser.add_argument("--wm-epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    out_dir = Path(args.out) / args.env
    out_dir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    sac_steps = args.sac_steps or (45_000 if args.env == "cartpole3d" else 75_000)
    print(f"[Stage 1] env={args.env} device={device} sac_steps={sac_steps} wm_epochs={args.wm_epochs}")

    env = RTVectorEnv(args.env, num_envs=16, num_threads=8, regime="nominal", randomize=False)
    sac_cfg = SACConfig(
        total_env_steps=sac_steps,
        warmup_steps=3_000,
        batch_size=256,
        hidden_dim=256,
        updates_per_vec_step=2,
        seed=args.seed,
    )
    sac_agent, dataset, _ = train_sac_and_collect(env, sac_cfg, device)
    sac_agent.save(str(out_dir / "sac_nominal.pt"))

    # Add noisy-expert & pure-expert rollouts to ensure broad high-reward state coverage
    rng = np.random.default_rng(args.seed + 1)
    extra_ds, _ = collect_episodes(
        env,
        lambda obs: sac_agent.select_action(obs, deterministic=False)
        + rng.normal(0.0, 0.2, size=(obs.shape[0], env.act_dim)).astype(np.float32),
        target_transitions=12_000,
        seed=args.seed + 100,
    )
    for ep in extra_ds.episodes:
        dataset.add_episode(ep)

    dataset.save_npz(out_dir / "nominal_dataset.npz")
    train_ds, val_ds = dataset.train_val_split(val_frac=0.15, seed=args.seed)
    print(
        f"[Stage 1] Dataset: {dataset.num_transitions} transitions "
        f"({len(train_ds.episodes)} train / {len(val_ds.episodes)} val episodes)"
    )

    wm = ProbabilisticDynamicsEnsemble(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        env_name=args.env,
        ensemble_size=5,
        hidden_dim=256,
        num_layers=3,
    )
    wm_cfg = WorldModelTrainConfig(
        epochs=args.wm_epochs,
        batch_size=256,
        lr=1e-3,
        rollout_horizon=6,
        rollout_weight=0.5,
        seed=args.seed,
    )
    hist = train_world_model(wm, train_ds, val_ds, wm_cfg, device)
    torch.save(
        {
            "state_dict": wm.state_dict(),
            "obs_dim": env.obs_dim,
            "act_dim": env.act_dim,
            "env_name": args.env,
            "ensemble_size": wm.ensemble_size,
            "hidden_dim": wm.hidden_dim,
        },
        out_dir / "stage1_wm_nominal.pt",
    )

    drift_res = evaluate_open_loop_drift(wm, val_ds, horizons=(1, 5, 10, 25, 40), device=device)
    sac_eval = evaluate_sac_policy(args.env, sac_agent, regime="nominal", num_episodes=8, seed=500)
    mppi_cfg = MPPIConfig(
        horizon=18 if args.env == "cartpole3d" else 20,
        num_samples=512,
        num_iters=2,
        temperature=0.5,
        noise_sigma=0.45,
        uncertainty_penalty=0.10,
    )
    mppi_eval = evaluate_mppi_controller(
        args.env,
        wm,
        mppi_cfg,
        device=device,
        regime="nominal",
        num_episodes=6,
        max_eval_steps=300 if args.env == "cartpole3d" else 250,
        seed=500,
    )

    onnx_res = export_world_model_onnx(
        wm,
        out_dir / f"{args.env}_nominal_wm.onnx",
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        fixture_path=out_dir / "nominal_parity_fixture.npz",
    )

    plot_drift_comparison(
        {"Stage 1 Nominal WM": drift_res},
        f"{args.env} — Stage 1 Nominal Rollout",
        out_dir / "stage1_drift.png",
    )
    plot_uncertainty_calibration(
        drift_res,
        f"{args.env} — Stage 1 Uncertainty Calibration",
        out_dir / "stage1_calibration.png",
    )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )

    metrics = {
        "env": args.env,
        "device": str(device),
        "peak_vram_mb": peak_vram_mb,
        "num_transitions": dataset.num_transitions,
        "final_val_mse": hist["val_mse"][-1],
        "final_val_nll": hist["val_nll"][-1],
        "open_loop_horizons": drift_res["horizons"],
        "reward_rmse": drift_res["reward_rmse"],
        "uncertainty_error_corr": drift_res["uncertainty_error_corr"],
        "sac_nominal_eval": sac_eval,
        "mppi_nominal_eval": mppi_eval,
        "onnx_max_abs_diff": onnx_res["max_abs_diff"],
    }
    (out_dir / "stage1_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
