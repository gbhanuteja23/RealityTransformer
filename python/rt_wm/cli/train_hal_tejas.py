"""End-to-end CUDA training pipeline for HAL Tejas 6-DOF Fighter Jet Takeoff & Landing.

Trains:
  1. Command-conditioned Normalized Neural Flight Pilot via Interactive DAgger + SAC-BC RL
     inside RealityTransformer's 6-DOF Jolt environment (takeoff -> climb -> cruise -> on-demand landing)
     -> exports runs/hal_tejas/hal_tejas_pilot.onnx (with embedded input standardization)
  2. Stage 1 Nominal K=5 Probabilistic Dynamics World Model (28-D rot6d obs, 4-D ctrl)
     -> exports runs/hal_tejas/hal_tejas_nominal_wm.onnx
  3. Stage 2 High-Fidelity Residual Physics Adapter (crosswinds, Dryden gusts, drag, wet/dry friction)
     -> exports runs/hal_tejas/hal_tejas_hifi_wm.onnx + tejas_parity_fixture.bin
        + tejas_ghost_trajectory_hifi.json + drift & calibration plots
  4. Automatically stages trained .onnx models & trajectory into build/bin/examples/
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rt_wm.data.replay_buffer import TrajectoryDataset
from rt_wm.data.rotation6d import rot6d_to_rotmat_np
from rt_wm.envs.gym_wrapper import RTVectorEnv
from rt_wm.eval.rollout_bench import (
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
from rt_wm.models.onnx_export import export_sac_pilot_onnx, export_world_model_onnx
from rt_wm.models.residual_adapter import (
    ResidualPhysicsWorldModel,
    ResidualTrainConfig,
    train_residual_adapter,
)
from rt_wm.rl.sac import FlatReplayBuffer, TwinQCritic, collect_episodes


class NormalizedSquashedActor(nn.Module):
    """Input-standardized SquashedGaussianActor whose normalization is baked into the ONNX graph."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim // 2, act_dim)
        self.log_std_head = nn.Linear(hidden_dim // 2, act_dim)

    def set_normalizer(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.obs_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.obs_mean.device))
        self.obs_std.copy_(torch.as_tensor(np.maximum(std, 1e-3), dtype=torch.float32, device=self.obs_std.device))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (obs - self.obs_mean) / self.obs_std
        h = self.net(x)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), -5.0, 1.0)
        return mean, log_std

    @torch.no_grad()
    def act_np(self, obs_np: np.ndarray, device: torch.device, noise_std: float = 0.0) -> np.ndarray:
        t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
        single = t.ndim == 1
        if single:
            t = t.unsqueeze(0)
        mean, _ = self.forward(t)
        act = torch.tanh(mean).cpu().numpy()
        if noise_std > 0.0:
            act = np.clip(act + np.random.normal(0.0, noise_std, size=act.shape), -1.0, 1.0)
        return (act[0] if single else act).astype(np.float32)


def fbw_teacher_policy(obs_28: np.ndarray) -> np.ndarray:
    """Classical fly-by-wire takeoff/cruise/glideslope-landing controller used for interactive DAgger + SAC-BC."""
    obs = np.asarray(obs_28, dtype=np.float32)
    single = obs.ndim == 1
    if single:
        obs = obs[None, :]

    B = obs.shape[0]
    actions = np.zeros((B, 4), dtype=np.float32)

    R = rot6d_to_rotmat_np(obs[:, 3:9])
    port = R[:, :, 0]
    up = R[:, :, 1]
    fwd = R[:, :, 2]

    pitch = np.arcsin(np.clip(fwd[:, 1], -1.0, 1.0))
    roll = np.arctan2(port[:, 1], np.where(np.abs(up[:, 1]) > 0.05, up[:, 1], 0.05))
    yaw = np.arctan2(fwd[:, 0], np.where(np.abs(fwd[:, 2]) > 0.05, fwd[:, 2], 0.05))

    x = obs[:, 0]
    alt = obs[:, 1]
    vx = obs[:, 9]
    vy = obs[:, 10]
    wx = obs[:, 12]
    wy = obs[:, 13]
    wz = obs[:, 14]
    airspeed = obs[:, 18]
    on_ground = obs[:, 22] > 0.5
    landing_cmd = obs[:, 23] > 0.5
    target_alt = obs[:, 24]
    target_spd = obs[:, 25]

    for i in range(B):
        desired_yaw = np.clip(-0.012 * x[i] - 0.015 * vx[i], -0.22, 0.22)
        yaw_err = desired_yaw - yaw[i]
        u_yaw = np.clip(-2.2 * yaw_err + 0.5 * wy[i], -1.0, 1.0)

        desired_roll = np.clip(-0.015 * x[i] - 0.02 * vx[i], -0.25, 0.25) if not on_ground[i] else 0.0
        u_roll = np.clip(2.4 * (desired_roll - roll[i]) - 0.65 * wz[i], -1.0, 1.0)

        if not landing_cmd[i]:
            if on_ground[i]:
                u_thr = 1.0
                target_pitch = 0.20 if airspeed[i] > 56.0 else 0.01
                u_pitch = np.clip(3.6 * (target_pitch - pitch[i]) + 0.8 * wx[i], -1.0, 1.0)
            else:
                alt_err = target_alt[i] - alt[i]
                target_vy = np.clip(0.28 * alt_err, -6.0, 12.0)
                target_pitch = np.clip(0.08 + 0.030 * (target_vy - vy[i]), -0.20, 0.30)
                u_pitch = np.clip(3.8 * (target_pitch - pitch[i]) + 0.9 * wx[i], -1.0, 1.0)
                spd_err = target_spd[i] - airspeed[i]
                u_thr = np.clip(-0.15 + 0.06 * spd_err + 0.04 * (target_vy - vy[i]), -0.8, 1.0)
        else:
            if not on_ground[i]:
                target_vy = -np.clip(0.18 * alt[i] + 0.45, 0.7, 7.0)
                flare_bias = 0.12 if alt[i] < 12.0 else 0.04
                target_pitch = np.clip(flare_bias + 0.036 * (target_vy - vy[i]), -0.18, 0.24)
                u_pitch = np.clip(4.0 * (target_pitch - pitch[i]) + 0.95 * wx[i], -1.0, 1.0)
                spd_err = target_spd[i] - airspeed[i]
                u_thr = np.clip(-0.35 + 0.045 * spd_err, -0.95, 0.65)
            else:
                u_thr = -1.0
                u_pitch = np.clip(2.0 * (0.0 - pitch[i]) + 0.6 * wx[i], -0.4, 0.4)

        actions[i] = [u_thr, u_pitch, u_roll, u_yaw]

    return actions[0] if single else actions


def evaluate_tejas_mission(
    policy_fn,
    regime: str = "nominal",
    randomize: bool = False,
    num_episodes: int = 8,
    seed: int = 700,
) -> dict:
    """Evaluate complete Takeoff -> Cruise -> Auto-Landing -> Full Stop missions."""
    env = RTVectorEnv("hal_tejas3d", num_envs=1, num_threads=1, regime=regime, randomize=randomize)
    env.set_command_flag(1, 1.0)  # auto_landing_trigger = True
    env.set_command_flag(2, 0.0)  # 100% full ground-roll takeoff-to-landing missions

    returns = []
    takeoffs = 0
    landings = 0
    full_stops = 0
    touchdown_vys = []
    max_alts = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_ret = 0.0
        took_off = False
        landed = False
        stopped = False
        peak_alt = 0.0
        prev_on_ground = True

        for _ in range(1800):
            act = np.clip(policy_fn(obs), -1.0, 1.0).astype(np.float32)
            obs, rew, term, trunc, info = env.step(act)
            ep_ret += float(rew[0])

            done = bool(term[0] or trunc[0])
            check_obs = info["final_observation"] if (done and "final_observation" in info) else obs

            alt = float(check_obs[0, 1])
            vy = float(check_obs[0, 10])
            vz = float(check_obs[0, 11])
            on_ground = bool(check_obs[0, 22] > 0.5)
            landing_cmd = bool(check_obs[0, 23] > 0.5)
            phase_norm = float(check_obs[0, 27])

            peak_alt = max(peak_alt, alt)
            if not on_ground and alt > 15.0:
                took_off = True
            if landing_cmd and (not prev_on_ground) and on_ground and (not landed):
                landed = True
                touchdown_vys.append(abs(vy))
            if phase_norm >= 0.95 or (landing_cmd and on_ground and abs(vz) < 2.0):
                stopped = True
            prev_on_ground = on_ground

            if done:
                break

        returns.append(ep_ret)
        max_alts.append(peak_alt)
        takeoffs += int(took_off)
        landings += int(landed)
        full_stops += int(stopped)

    return {
        "episodes": num_episodes,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "takeoff_rate": float(takeoffs / num_episodes),
        "touchdown_rate": float(landings / num_episodes),
        "full_stop_rate": float(full_stops / num_episodes),
        "mean_peak_alt_m": float(np.mean(max_alts)),
        "mean_touchdown_vy_mps": float(np.mean(touchdown_vys)) if touchdown_vys else float("nan"),
    }


def train_tejas_neural_pilot(
    env_nom: RTVectorEnv,
    env_hifi: RTVectorEnv,
    device: torch.device,
    seed: int = 42,
    dagger_rounds: int = 5,
) -> tuple[NormalizedSquashedActor, TrajectoryDataset]:
    """Train a normalized command-conditioned 6-DOF neural pilot via Interactive DAgger + SAC-BC
    across both Nominal and High-Fidelity (crosswinds, gusts, friction-randomized) Jolt environments."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    actor = NormalizedSquashedActor(env_nom.obs_dim, env_nom.act_dim, hidden_dim=256).to(device)
    critic = TwinQCritic(env_nom.obs_dim, env_nom.act_dim, hidden_dim=256).to(device)
    critic_target = TwinQCritic(env_nom.obs_dim, env_nom.act_dim, hidden_dim=256).to(device)
    critic_target.load_state_dict(critic.state_dict())

    actor_opt = torch.optim.Adam(actor.parameters(), lr=8e-4)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=8e-4)
    replay = FlatReplayBuffer(250_000, env_nom.obs_dim, env_nom.act_dim)
    dataset = TrajectoryDataset(env_nom.obs_dim, env_nom.act_dim)

    obs_bank: list[np.ndarray] = []
    act_bank: list[np.ndarray] = []

    def ingest_dataset(ds: TrajectoryDataset, record_for_wm: bool) -> None:
        for ep in ds.episodes:
            if record_for_wm:
                dataset.add_episode(ep)
            replay.add_batch(ep.obs, ep.actions, ep.rewards, ep.next_obs, ep.dones)
            obs_bank.append(ep.obs)
            act_bank.append(fbw_teacher_policy(ep.obs))

    # Round 0: Seed with diverse noisy Nominal + Hi-Fi flights
    print("[Pilot] Round 0: Collecting initial Nominal + Hi-Fi flight rollouts...", flush=True)
    ds0_nom, r0_nom = collect_episodes(
        env_nom,
        lambda o: fbw_teacher_policy(o) + rng.normal(0.0, 0.12, size=(o.shape[0], 4)).astype(np.float32),
        target_transitions=22_000,
        seed=seed + 10,
    )
    ds0_hi, r0_hi = collect_episodes(
        env_hifi,
        lambda o: fbw_teacher_policy(o) + rng.normal(0.0, 0.10, size=(o.shape[0], 4)).astype(np.float32),
        target_transitions=16_000,
        seed=seed + 20,
    )
    ingest_dataset(ds0_nom, record_for_wm=True)
    ingest_dataset(ds0_hi, record_for_wm=False)

    all_obs_init = np.concatenate(obs_bank, axis=0)
    actor.set_normalizer(all_obs_init.mean(axis=0), all_obs_init.std(axis=0))
    print(
        f"[Pilot] Round 0 seeded {all_obs_init.shape[0]} transitions "
        f"(nom ret={np.mean(r0_nom):.1f}, hifi ret={np.mean(r0_hi):.1f})",
        flush=True,
    )

    best_score = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}

    for rd in range(dagger_rounds):
        # Train actor (SAC-BC Q-regularized policy improvement) + Twin-Q critic on aggregated interactive dataset
        X = torch.as_tensor(np.concatenate(obs_bank, axis=0), dtype=torch.float32, device=device)
        Y = torch.as_tensor(np.concatenate(act_bank, axis=0), dtype=torch.float32, device=device)
        n_samples = X.shape[0]
        epochs = 32 if rd == 0 else 18

        for ep in range(epochs):
            perm = torch.randperm(n_samples, device=device)
            bc_loss_sum = 0.0
            n_batches = 0
            for start in range(0, n_samples, 512):
                idx = perm[start : start + 512]
                xb = X[idx]
                yb = Y[idx]

                # 1. Twin-Q Critic update on real Jolt transitions
                s_b, a_b, r_b, ns_b, d_b = replay.sample(512, device, rng)
                with torch.no_grad():
                    nm, _ = actor(ns_b)
                    na = torch.tanh(nm)
                    # Normalize inputs to critic too using actor's normalizer
                    ns_norm = (ns_b - actor.obs_mean) / actor.obs_std
                    tq1, tq2 = critic_target(ns_norm, na)
                    target_q = r_b + 0.99 * (1.0 - d_b) * torch.minimum(tq1, tq2)
                s_norm = (s_b - actor.obs_mean) / actor.obs_std
                q1, q2 = critic(s_norm, a_b)
                c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                critic_opt.zero_grad()
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                critic_opt.step()
                with torch.no_grad():
                    for p, pt in zip(critic.parameters(), critic_target.parameters()):
                        pt.data.mul_(0.995).add_(0.005 * p.data)

                # 2. Conservative SAC-BC actor update (TD3+BC normalization + tight action cloning)
                mean, _ = actor(xb)
                pred_a = torch.tanh(mean)
                bc_loss = F.smooth_l1_loss(pred_a, yb, beta=0.05)

                xb_norm = (xb - actor.obs_mean) / actor.obs_std
                q_pi, _ = critic(xb_norm, pred_a)
                # Normalize Q-term conservatively so RL refines without destabilizing 6-DOF flight
                q_scale = torch.clamp(q_pi.abs().mean().detach(), min=1.0)
                q_weight = 0.015 if rd >= 1 else 0.0
                a_loss = bc_loss - q_weight * (q_pi.mean() / q_scale)

                actor_opt.zero_grad()
                a_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                actor_opt.step()

                bc_loss_sum += float(bc_loss.item())
                n_batches += 1

        ev_nom = evaluate_tejas_mission(lambda o: actor.act_np(o, device), "nominal", False, 6, seed=900 + rd * 10)
        ev_hi = evaluate_tejas_mission(lambda o: actor.act_np(o, device), "high_fidelity", False, 6, seed=950 + rd * 10)
        score = (
            ev_nom["mean_return"]
            + ev_hi["mean_return"]
            + 1500.0 * (ev_nom["full_stop_rate"] + ev_hi["full_stop_rate"])
            + 600.0 * (ev_nom["touchdown_rate"] + ev_hi["touchdown_rate"])
        )
        print(
            f"[Pilot] Round {rd + 1}/{dagger_rounds} loss={bc_loss_sum / max(1, n_batches):.5f} | "
            f"NOM: ret={ev_nom['mean_return']:.0f} TO={ev_nom['takeoff_rate']*100:.0f}% "
            f"TD={ev_nom['touchdown_rate']*100:.0f}% STOP={ev_nom['full_stop_rate']*100:.0f}% | "
            f"HIFI: ret={ev_hi['mean_return']:.0f} TO={ev_hi['takeoff_rate']*100:.0f}% "
            f"TD={ev_hi['touchdown_rate']*100:.0f}% STOP={ev_hi['full_stop_rate']*100:.0f}%",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}

        # Collect on-policy neural pilot rollouts in Jolt to close any covariate shift (DAgger)
        if rd < dagger_rounds - 1:
            ds_on_nom, _ = collect_episodes(
                env_nom,
                lambda o: actor.act_np(o, device, noise_std=0.05),
                target_transitions=10_000,
                seed=seed + 100 + rd * 17,
            )
            ds_on_hi, _ = collect_episodes(
                env_hifi,
                lambda o: actor.act_np(o, device, noise_std=0.05),
                target_transitions=8_000,
                seed=seed + 200 + rd * 17,
            )
            ingest_dataset(ds_on_nom, record_for_wm=True)
            ingest_dataset(ds_on_hi, record_for_wm=False)

    actor.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return actor, dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HAL Tejas 6-DOF Neural Pilot & Stage 1/2 World Models")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default="runs/hal_tejas")
    parser.add_argument("--dagger-rounds", type=int, default=4)
    parser.add_argument("--wm-epochs", type=int, default=45)
    parser.add_argument("--hifi-transitions", type=int, default=22_000)
    parser.add_argument("--hifi-epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Reuse existing pilot & Stage 1 WM checkpoints if present")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(f"=== [HAL Tejas 6-DOF] Training on device={device} -> {out_dir} ===", flush=True)

    # 1. Train (or resume) command-conditioned neural flight pilot across Nominal + High-Fidelity wind/gusts
    env_nom = RTVectorEnv("hal_tejas3d", num_envs=16, num_threads=8, regime="nominal", randomize=False)
    env_hifi = RTVectorEnv("hal_tejas3d", num_envs=16, num_threads=8, regime="high_fidelity", randomize=True)

    pilot_ckpt = out_dir / "hal_tejas_pilot.pt"
    nom_ds_path = out_dir / "nominal_dataset.npz"
    if args.resume and pilot_ckpt.exists() and nom_ds_path.exists():
        print(f"[Resume] Loading existing pilot checkpoint {pilot_ckpt} & {nom_ds_path}", flush=True)
        pilot_actor = NormalizedSquashedActor(env_nom.obs_dim, env_nom.act_dim, hidden_dim=256).to(device)
        pilot_actor.load_state_dict(torch.load(pilot_ckpt, map_location=device, weights_only=True))
        pilot_actor.eval()
        dataset = TrajectoryDataset.load_npz(nom_ds_path)
    else:
        pilot_actor, dataset = train_tejas_neural_pilot(
            env_nom, env_hifi, device, seed=args.seed, dagger_rounds=args.dagger_rounds
        )
        torch.save(pilot_actor.state_dict(), pilot_ckpt)
        dataset.save_npz(nom_ds_path)

    pilot_onnx_info = export_sac_pilot_onnx(
        pilot_actor,
        out_dir / "hal_tejas_pilot.onnx",
        obs_dim=env_nom.obs_dim,
        act_dim=env_nom.act_dim,
    )
    print(f"[Pilot] Exported {pilot_onnx_info['onnx_path']} (parity={pilot_onnx_info['max_abs_diff']:.2e})", flush=True)

    pilot_eval_nom = evaluate_tejas_mission(
        lambda o: pilot_actor.act_np(o, device),
        regime="nominal",
        randomize=False,
        num_episodes=8,
        seed=1200,
    )
    pilot_eval_hifi = evaluate_tejas_mission(
        lambda o: pilot_actor.act_np(o, device),
        regime="high_fidelity",
        randomize=False,
        num_episodes=8,
        seed=1300,
    )
    print(f"[Pilot] Final Eval Nominal: {pilot_eval_nom}", flush=True)
    print(f"[Pilot] Final Eval Hi-Fi:   {pilot_eval_hifi}", flush=True)

    train_ds, val_ds = dataset.train_val_split(val_frac=0.15, seed=args.seed)
    print(
        f"[Stage 1 WM] Dataset: {dataset.num_transitions} transitions "
        f"({len(train_ds.episodes)} train / {len(val_ds.episodes)} val eps)",
        flush=True,
    )

    # 2. Train (or resume) Stage 1 Nominal K=5 Probabilistic Dynamics World Model
    wm_nom = ProbabilisticDynamicsEnsemble(
        obs_dim=env_nom.obs_dim,
        act_dim=env_nom.act_dim,
        env_name="hal_tejas3d",
        ensemble_size=5,
        hidden_dim=256,
        num_layers=3,
    )
    stage1_ckpt = out_dir / "stage1_wm_nominal.pt"
    if args.resume and stage1_ckpt.exists():
        print(f"[Resume] Loading existing Stage 1 World Model {stage1_ckpt}", flush=True)
        ckpt = torch.load(stage1_ckpt, map_location=device, weights_only=True)
        wm_nom.load_state_dict(ckpt["state_dict"])
        wm_nom.to(device).eval()
    else:
        wm_cfg = WorldModelTrainConfig(
            epochs=args.wm_epochs,
            batch_size=512,
            lr=1e-3,
            rollout_horizon=6,
            rollout_weight=0.5,
            seed=args.seed,
        )
        train_world_model(wm_nom, train_ds, val_ds, wm_cfg, device)
        torch.save(
            {
                "state_dict": wm_nom.state_dict(),
                "obs_dim": env_nom.obs_dim,
                "act_dim": env_nom.act_dim,
                "env_name": "hal_tejas3d",
                "ensemble_size": wm_nom.ensemble_size,
                "hidden_dim": wm_nom.hidden_dim,
            },
            stage1_ckpt,
        )
    nom_drift = evaluate_open_loop_drift(wm_nom, val_ds, horizons=(1, 5, 10, 25, 40), device=device)
    nom_onnx_info = export_world_model_onnx(
        wm_nom,
        out_dir / "hal_tejas_nominal_wm.onnx",
        obs_dim=env_nom.obs_dim,
        act_dim=env_nom.act_dim,
        atol=2e-3,
    )
    print(
        f"[Stage 1 WM] Nominal 25-step pos err={nom_drift['horizons']['25']['pos_err_m']:.3f}m "
        f"ONNX diff={nom_onnx_info['max_abs_diff']:.2e}",
        flush=True,
    )

    # 3. Stage 2 High-Fidelity Residual Physics Adaptation (crosswinds, Dryden gusts, drag, wet/dry friction)
    hifi_ds_path = out_dir / "hifi_dataset.npz"
    stage2_ckpt = out_dir / "stage2_wm_residual.pt"
    if args.resume and hifi_ds_path.exists():
        hifi_ds = TrajectoryDataset.load_npz(hifi_ds_path)
    else:
        hifi_ds, _ = collect_episodes(
            env_hifi,
            lambda o: pilot_actor.act_np(o, device, noise_std=0.08),
            target_transitions=args.hifi_transitions,
            seed=args.seed + 500,
        )
        hifi_ds.save_npz(hifi_ds_path)
    hifi_train, hifi_val = hifi_ds.train_val_split(val_frac=0.20, seed=args.seed)

    zero_shot_hifi = evaluate_open_loop_drift(wm_nom, hifi_val, horizons=(1, 5, 10, 25, 40), device=device)
    res_model = ResidualPhysicsWorldModel(wm_nom, res_hidden_dim=128)
    if args.resume and stage2_ckpt.exists():
        print(f"[Resume] Loading existing Stage 2 Residual World Model {stage2_ckpt}", flush=True)
        ckpt2 = torch.load(stage2_ckpt, map_location=device, weights_only=True)
        res_model.load_state_dict(ckpt2["state_dict"])
        res_model.to(device).eval()
    else:
        res_cfg = ResidualTrainConfig(
            epochs=args.hifi_epochs,
            batch_size=512,
            lr=1e-3,
            rollout_horizon=6,
            rollout_weight=0.5,
            seed=args.seed,
        )
        train_residual_adapter(res_model, hifi_train, hifi_val, res_cfg, device)
        torch.save(
            {
                "state_dict": res_model.state_dict(),
                "obs_dim": env_hifi.obs_dim,
                "act_dim": env_hifi.act_dim,
                "env_name": "hal_tejas3d",
            },
            stage2_ckpt,
        )

    adapted_hifi = evaluate_open_loop_drift(res_model, hifi_val, horizons=(1, 5, 10, 25, 40), device=device)
    hifi_onnx_info = export_world_model_onnx(
        res_model,
        out_dir / "hal_tejas_hifi_wm.onnx",
        obs_dim=env_hifi.obs_dim,
        act_dim=env_hifi.act_dim,
        fixture_path=out_dir / "tejas_parity_fixture.npz",
        atol=2e-3,
    )
    print(
        f"[Stage 2 WM] Zero-Shot 25-step={zero_shot_hifi['horizons']['25']['pos_err_m']:.3f}m -> "
        f"Residual 25-step={adapted_hifi['horizons']['25']['pos_err_m']:.3f}m "
        f"(ONNX diff={hifi_onnx_info['max_abs_diff']:.2e})",
        flush=True,
    )

    # Plots & Ghost Comparison Trajectory JSON
    plot_drift_comparison(
        {
            "Stage 1 Zero-Shot on Hi-Fi Wind/Gusts": zero_shot_hifi,
            "Stage 2 Residual Adapted (Hi-Fi)": adapted_hifi,
        },
        "HAL Tejas 6-DOF Stage 2 High-Fidelity Residual Adaptation",
        out_dir / "tejas_stage2_hifi_comparison.png",
    )
    plot_uncertainty_calibration(
        adapted_hifi,
        "HAL Tejas 6-DOF Epistemic Uncertainty Calibration",
        out_dir / "tejas_stage2_calibration.png",
    )
    export_ghost_comparison_trajectory(
        env_name="hal_tejas3d",
        model=res_model,
        policy_fn=lambda o: pilot_actor.act_np(o, device),
        out_json_path=out_dir / "tejas_ghost_trajectory_hifi.json",
        device=device,
        regime="high_fidelity",
        num_steps=300,
        ghost_reanchor_every=25,
        seed=2026,
    )

    # Auto-stage trained artifacts into build/bin/examples/ for instant Studio launch
    examples_dir = Path("build/bin/examples")
    examples_dir.mkdir(parents=True, exist_ok=True)
    for fname in [
        "hal_tejas_pilot.onnx",
        "hal_tejas_nominal_wm.onnx",
        "hal_tejas_hifi_wm.onnx",
        "tejas_parity_fixture.bin",
        "tejas_ghost_trajectory_hifi.json",
    ]:
        src = out_dir / fname
        if src.exists():
            shutil.copy2(src, examples_dir / fname)
    print(f"[Stage] Staged HAL Tejas ONNX pilot & World Models into {examples_dir}", flush=True)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )
    summary = {
        "env": "hal_tejas3d",
        "device": str(device),
        "peak_vram_mb": peak_vram_mb,
        "pilot_eval_nominal": pilot_eval_nom,
        "pilot_eval_hifi": pilot_eval_hifi,
        "pilot_onnx": pilot_onnx_info,
        "stage1_nominal_drift": nom_drift["horizons"],
        "stage2_zero_shot_hifi": zero_shot_hifi["horizons"],
        "stage2_residual_hifi": adapted_hifi["horizons"],
        "stage2_onnx": hifi_onnx_info,
    }
    (out_dir / "hal_tejas_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== [HAL Tejas 6-DOF] DONE! Peak VRAM: {peak_vram_mb:.1f} MiB ===", flush=True)


if __name__ == "__main__":
    main()
