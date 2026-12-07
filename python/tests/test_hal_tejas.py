"""Unit & parity tests for HAL Tejas 6-DOF Flight environment, 6D rotations, and ONNX pilot export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rt_wm.data.rotation6d import decode_tejas_obs_np, encode_tejas_obs_np, normalize_env_state_torch
from rt_wm.envs.gym_wrapper import RTVectorEnv
from rt_wm.models.onnx_export import export_sac_pilot_onnx
from rt_wm.rl.sac import SquashedGaussianActor


def test_tejas_rot6d_roundtrip() -> None:
    rng = np.random.default_rng(123)
    raw = rng.normal(0.0, 1.0, size=(16, 26)).astype(np.float32)
    q = raw[:, 3:7]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[:, 3:4] < 0.0, -q, q)
    raw[:, 3:7] = q

    enc = encode_tejas_obs_np(raw)
    assert enc.shape == (16, 28)
    dec = decode_tejas_obs_np(enc)
    assert dec.shape == (16, 26)
    assert np.allclose(dec, raw, atol=1e-5)

    # Manifold normalization preserves valid 6D rotation
    t = torch.from_numpy(enc)
    t_norm = normalize_env_state_torch(t, "hal_tejas3d")
    assert torch.allclose(t_norm, t, atol=1e-5)


def test_tejas_vec_env_command_and_flight() -> None:
    env = RTVectorEnv("hal_tejas3d", num_envs=4, num_threads=2, regime="nominal", use_rot6d=True)
    assert env.obs_dim == 28
    assert env.act_dim == 4

    env.set_command_flag(1, 0.0)  # disable auto trigger -> fresh runway start
    obs, _ = env.reset(seed=42)
    assert obs.shape == (4, 28)
    assert np.all(obs[:, 22] > 0.5)  # on_ground
    assert np.all(obs[:, 23] < 0.5)  # landing_cmd == 0

    # Flip landing command live
    env.set_command_flag(0, 1.0)
    act = np.zeros((4, 4), dtype=np.float32)
    obs2, rew, term, trunc, _ = env.step(act)
    assert obs2.shape == (4, 28)
    assert np.all(obs2[:, 23] > 0.5)  # landing_cmd == 1 reflected immediately
    assert np.all(np.isfinite(obs2))
    assert np.all(np.isfinite(rew))


def test_sac_pilot_onnx_export(tmp_path: Path) -> None:
    actor = SquashedGaussianActor(obs_dim=28, act_dim=4, hidden_dim=64)
    onnx_path = tmp_path / "test_tejas_pilot.onnx"
    info = export_sac_pilot_onnx(actor, onnx_path, obs_dim=28, act_dim=4)
    assert onnx_path.exists()
    assert info["max_abs_diff"] < 1e-4
