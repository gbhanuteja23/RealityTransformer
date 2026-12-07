"""Multi-step World Model rollout drift, uncertainty calibration, and SAC vs. MPPI benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from rt_wm.data.replay_buffer import TrajectoryDataset
from rt_wm.envs.gym_wrapper import RTVectorEnv
from rt_wm.rl.mppi import MPPIConfig, MPPIPlanner
from rt_wm.rl.sac import SACAgent


@torch.no_grad()
def evaluate_open_loop_drift(
    model: torch.nn.Module,
    val_ds: TrajectoryDataset,
    horizons: tuple[int, ...] = (1, 5, 10, 25, 40),
    num_eval_windows: int = 128,
    device: torch.device = torch.device("cpu"),
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute multi-step open-loop RMSE, position drift (m), and epistemic uncertainty."""
    model.eval()
    max_h = max(horizons)
    rng = np.random.default_rng(seed)
    seq = val_ds.sample_sequences(num_eval_windows, max_h, rng)

    s0 = torch.as_tensor(seq["obs"][:, 0], dtype=torch.float32, device=device)
    acts = torch.as_tensor(seq["actions"], dtype=torch.float32, device=device)
    gt_next = seq["next_obs"]  # [B, max_h, obs_dim]
    dones = seq["dones"]       # [B, max_h]

    # Build alive mask so terminated episodes don't distort post-reset drift
    alive = np.ones((num_eval_windows, max_h), dtype=np.float32)
    for t in range(1, max_h):
        alive[:, t] = alive[:, t - 1] * (1.0 - dones[:, t - 1])

    pred_states, epi_stds, pred_rews = model.rollout_deterministic(s0, acts)
    pred_np = pred_states.cpu().numpy()
    std_np = epi_stds.cpu().numpy()
    rew_np = pred_rews.cpu().numpy()

    sq_err = (pred_np - gt_next) ** 2  # [B, H, D]
    per_step_rmse = []
    per_step_pos_err = []
    per_step_epi_std = []
    for t in range(max_h):
        m = alive[:, t] > 0.5
        if not np.any(m):
            per_step_rmse.append(float("nan"))
            per_step_pos_err.append(float("nan"))
            per_step_epi_std.append(float("nan"))
            continue
        per_step_rmse.append(float(np.sqrt(np.mean(sq_err[m, t]))))
        # Position error: rover+block XYZ (30/34-D), Tejas XYZ in meters (26/28-D), or cart_x (10-D)
        if gt_next.shape[-1] >= 30:
            r_err = np.linalg.norm(pred_np[m, t, 0:3] - gt_next[m, t, 0:3], axis=-1)
            b_idx = 15 if gt_next.shape[-1] == 34 else 13
            b_err = np.linalg.norm(pred_np[m, t, b_idx : b_idx + 3] - gt_next[m, t, b_idx : b_idx + 3], axis=-1)
            per_step_pos_err.append(float(0.5 * (r_err.mean() + b_err.mean())))
        elif gt_next.shape[-1] in (26, 28):
            diff_xyz = pred_np[m, t, 0:3] - gt_next[m, t, 0:3]
            diff_xyz = diff_xyz.copy()
            diff_xyz[:, 2] *= 1000.0  # Convert z_km back to meters for exact metric drift
            per_step_pos_err.append(float(np.linalg.norm(diff_xyz, axis=-1).mean()))
        else:
            per_step_pos_err.append(float(np.abs(pred_np[m, t, 0] - gt_next[m, t, 0]).mean()))
        per_step_epi_std.append(float(std_np[m, t].mean()))

    summary_horizons = {}
    for h in horizons:
        idx = h - 1
        summary_horizons[str(h)] = {
            "rmse": per_step_rmse[idx],
            "pos_err_m": per_step_pos_err[idx],
            "epistemic_std": per_step_epi_std[idx],
        }

    # Reward prediction RMSE on valid transitions
    m_all = alive > 0.5
    rew_rmse = float(np.sqrt(np.mean((rew_np[m_all] - seq["rewards"][m_all]) ** 2)))

    # Uncertainty calibration: Pearson correlation between mean epistemic std and actual L2 error
    err_norm = np.sqrt(np.mean(sq_err[m_all], axis=-1))
    std_mean = np.mean(std_np[m_all], axis=-1)
    corr = float(np.corrcoef(std_mean, err_norm)[0, 1]) if err_norm.size > 4 else 0.0

    return {
        "horizons": summary_horizons,
        "per_step_rmse": per_step_rmse,
        "per_step_pos_err_m": per_step_pos_err,
        "per_step_epistemic_std": per_step_epi_std,
        "reward_rmse": rew_rmse,
        "uncertainty_error_corr": corr,
        "calibration_samples": {
            "pred_std": std_mean[:500].tolist(),
            "actual_rmse": err_norm[:500].tolist(),
        },
    }


def evaluate_sac_policy(
    env_name: str,
    agent: SACAgent,
    regime: str = "nominal",
    randomize: bool = False,
    num_episodes: int = 8,
    seed: int = 500,
) -> dict[str, float]:
    env = RTVectorEnv(env_name, num_envs=1, num_threads=1, regime=regime, randomize=randomize)
    returns: list[float] = []
    lengths: list[int] = []
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_ret = 0.0
        steps = 0
        done = False
        while not done and steps < env.spec.max_steps:
            act = agent.select_action(obs, deterministic=True)
            obs, rew, term, trunc, _ = env.step(act)
            ep_ret += float(rew[0])
            steps += 1
            done = bool(term[0] or trunc[0])
        returns.append(ep_ret)
        lengths.append(steps)
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean(lengths)),
    }


def evaluate_mppi_controller(
    env_name: str,
    model: torch.nn.Module,
    mppi_cfg: MPPIConfig,
    device: torch.device,
    regime: str = "nominal",
    randomize: bool = False,
    num_episodes: int = 6,
    max_eval_steps: int = 250,
    seed: int = 500,
) -> dict[str, float]:
    env = RTVectorEnv(env_name, num_envs=1, num_threads=1, regime=regime, randomize=randomize)
    planner = MPPIPlanner(model, mppi_cfg, device)
    returns: list[float] = []
    lengths: list[int] = []
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        planner.reset()
        ep_ret = 0.0
        steps = 0
        done = False
        while not done and steps < min(max_eval_steps, env.spec.max_steps):
            act = planner.act(obs[0])[None, :]
            obs, rew, term, trunc, _ = env.step(act)
            ep_ret += float(rew[0])
            steps += 1
            done = bool(term[0] or trunc[0])
        returns.append(ep_ret)
        lengths.append(steps)
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean(lengths)),
    }


def plot_drift_comparison(
    curves: dict[str, dict[str, Any]],
    title: str,
    out_path: str | Path,
) -> None:
    """Plot multi-step position drift and state RMSE across models."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=140)
    for label, res in curves.items():
        steps = np.arange(1, len(res["per_step_rmse"]) + 1)
        axes[0].plot(steps, res["per_step_pos_err_m"], linewidth=2.0, label=label)
        axes[1].plot(steps, res["per_step_rmse"], linewidth=2.0, label=label)

    axes[0].set_title(f"{title} — Position Drift (m)")
    axes[0].set_xlabel("Open-Loop Horizon (steps @ 60 Hz)")
    axes[0].set_ylabel("Mean Position Error (m)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title(f"{title} — Full-State RMSE")
    axes[1].set_xlabel("Open-Loop Horizon (steps @ 60 Hz)")
    axes[1].set_ylabel("State RMSE")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_uncertainty_calibration(
    eval_res: dict[str, Any],
    title: str,
    out_path: str | Path,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    samples = eval_res["calibration_samples"]
    x = np.asarray(samples["pred_std"], dtype=np.float32)
    y = np.asarray(samples["actual_rmse"], dtype=np.float32)

    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=140)
    ax.scatter(x, y, s=14, alpha=0.55)
    ax.set_title(f"{title} (r = {eval_res['uncertainty_error_corr']:.3f})")
    ax.set_xlabel("Predicted Epistemic Std (Ensemble Disagreement)")
    ax.set_ylabel("Actual Rollout State RMSE")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
