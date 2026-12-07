"""Export Ground-Truth + Ghost World-Model SceneSnapshot sequences for Phase 4 rendering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from rt_wm.data.rotation6d import decode_rover_obs_np, decode_tejas_obs_np
from rt_wm.envs.gym_wrapper import RTVectorEnv


@torch.no_grad()
def export_ghost_comparison_trajectory(
    env_name: str,
    model: torch.nn.Module,
    policy_fn: Callable[[np.ndarray], np.ndarray],
    out_json_path: str | Path,
    device: torch.device,
    regime: str = "high_fidelity",
    num_steps: int = 120,
    ghost_reanchor_every: int = 25,
    seed: int = 2026,
) -> dict:
    """Run an episode recording ground-truth Jolt bodies alongside open-loop World Model ghosts.

    Every `ghost_reanchor_every` steps, the World Model ghost re-anchors to ground truth so
    Phase 4's OpenGL 4.6 PBR / Compute Path Tracer can visualize multi-step ghost drift cleanly.
    """
    env = RTVectorEnv(env_name, num_envs=1, num_threads=1, regime=regime, randomize=False)
    obs, _ = env.reset(seed=seed)
    model.eval()

    ghost_obs = torch.as_tensor(obs, dtype=torch.float32, device=device)
    frames = []

    for step in range(num_steps):
        if step > 0 and (step % ghost_reanchor_every == 0):
            ghost_obs = torch.as_tensor(obs, dtype=torch.float32, device=device)

        act = np.clip(policy_fn(obs), -1.0, 1.0).astype(np.float32)
        act_t = torch.as_tensor(act, dtype=torch.float32, device=device)

        # Predict ghost next state + epistemic std
        pred_next, epi_std, pred_rew, _ = model(ghost_obs, act_t)
        ghost_obs = pred_next

        # Step ground truth
        obs, rew, term, trunc, _ = env.step(act)
        snap = env.capture_snapshot(0)

        gt_bodies = [
            {
                "body_id": int(b.body_id),
                "label": str(b.label),
                "shape": str(b.shape).split(".")[-1],
                "half_extents": [float(v) for v in b.half_extents],
                "pos": [float(v) for v in b.pos],
                "quat": [float(v) for v in b.quat],
                "is_static": bool(b.is_static),
            }
            for b in snap.ground_truth
        ]

        ghost_bodies = []
        pred_np = pred_next[0].cpu().numpy()
        std_scalar = float(epi_std[0].mean().cpu().item())

        if env_name == "rover_pusher3d":
            raw_pred = decode_rover_obs_np(pred_np) if pred_np.shape[-1] == 34 else pred_np
            # Match rover & target_block body_ids from snapshot
            id_by_label = {b["label"]: b["body_id"] for b in gt_bodies}
            if "rover" in id_by_label:
                ghost_bodies.append(
                    {
                        "body_id": id_by_label["rover"],
                        "label": "rover_ghost",
                        "pred_pos": [float(v) for v in raw_pred[0:3]],
                        "pred_quat": [float(v) for v in raw_pred[3:7]],
                        "epistemic_std": std_scalar,
                    }
                )
            if "target_block" in id_by_label:
                ghost_bodies.append(
                    {
                        "body_id": id_by_label["target_block"],
                        "label": "target_block_ghost",
                        "pred_pos": [float(v) for v in raw_pred[13:16]],
                        "pred_quat": [float(v) for v in raw_pred[16:20]],
                        "epistemic_std": std_scalar,
                    }
                )
        elif env_name in ("hal_tejas3d", "hal_tejas", "tejas"):
            raw_pred = decode_tejas_obs_np(pred_np) if pred_np.shape[-1] == 28 else pred_np
            id_by_label = {b["label"]: b["body_id"] for b in gt_bodies}
            if "hal_tejas" in id_by_label:
                ghost_bodies.append(
                    {
                        "body_id": id_by_label["hal_tejas"],
                        "label": "hal_tejas_ghost",
                        "pred_pos": [
                            float(raw_pred[0]),
                            float(raw_pred[1]) + 1.55,
                            float(raw_pred[2]) * 1000.0,
                        ],
                        "pred_quat": [float(v) for v in raw_pred[3:7]],
                        "epistemic_std": std_scalar,
                    }
                )

        frames.append(
            {
                "step_index": int(snap.step_index),
                "sim_time_sec": float(snap.sim_time_sec),
                "action": [float(v) for v in act[0]],
                "gt_reward": float(rew[0]),
                "pred_reward": float(pred_rew[0, 0].cpu().item()),
                "ground_truth": gt_bodies,
                "world_model_ghosts": ghost_bodies,
            }
        )

        if bool(term[0] or trunc[0]):
            break

    payload = {
        "schema_version": "1.0.0",
        "env_name": env_name,
        "regime": regime,
        "ghost_reanchor_every": ghost_reanchor_every,
        "num_frames": len(frames),
        "frames": frames,
    }

    out_path = Path(out_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
