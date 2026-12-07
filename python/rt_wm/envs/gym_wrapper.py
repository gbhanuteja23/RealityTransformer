"""Gymnasium-compatible VectorEnv wrapper over RealityTransformer's nanobind _rt_core."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from rt_wm import _rt_core
from rt_wm.data.rotation6d import encode_rover_obs_np, encode_tejas_obs_np


def make_regime_config(regime: str = "nominal", randomize: bool = True) -> _rt_core.PhysicsRegimeConfig:
    key = regime.lower().strip()
    if key == "nominal":
        return _rt_core.PhysicsRegimeConfig.make_nominal()
    if key in ("high_fidelity", "hifi", "hi_fi", "realistic"):
        return _rt_core.PhysicsRegimeConfig.make_high_fidelity(randomize=randomize)
    raise ValueError(f"Unknown physics regime: {regime!r}")


def parse_env_kind(env_name: str) -> _rt_core.EnvKind:
    key = env_name.lower().strip()
    if key in ("cartpole3d", "cartpole"):
        return _rt_core.EnvKind.CartPole3D
    if key in ("rover_pusher3d", "rover", "rover_pusher"):
        return _rt_core.EnvKind.RoverPusher3D
    if key in ("hal_tejas3d", "hal_tejas", "tejas", "hal_tejas_flight3d"):
        return _rt_core.EnvKind.HalTejasFlight3D
    raise ValueError(f"Unknown environment name: {env_name!r}")


class RTVectorEnv:
    """High-throughput vectorized environment backed by zero-copy C++20 Jolt buffers."""

    def __init__(
        self,
        env_name: str = "cartpole3d",
        num_envs: int = 16,
        num_threads: int = 0,
        regime: str = "nominal",
        randomize: bool = True,
        use_rot6d: bool = True,
    ) -> None:
        self.env_name = env_name.lower().strip()
        self.kind = parse_env_kind(self.env_name)
        self.use_rot6d = use_rot6d and (
            self.kind in (_rt_core.EnvKind.RoverPusher3D, _rt_core.EnvKind.HalTejasFlight3D)
        )

        cfg = make_regime_config(regime, randomize=randomize)
        self.core = _rt_core.VecEnv(self.kind, num_envs=num_envs, num_threads=num_threads, regime=cfg)
        self.spec = self.core.spec()
        self.num_envs = self.core.num_envs()

        # Persistent zero-copy NumPy views directly into C++ VecEnvRunner buffers
        self._obs_raw_view = self.core.obs_view()
        self._term_obs_raw_view = self.core.terminal_obs_view()
        self._reward_view = self.core.reward_view()
        self._terminated_view = self.core.terminated_view()
        self._truncated_view = self.core.truncated_view()

        if self.use_rot6d and self.kind == _rt_core.EnvKind.RoverPusher3D:
            obs_dim = 34
        elif self.use_rot6d and self.kind == _rt_core.EnvKind.HalTejasFlight3D:
            obs_dim = 28
        else:
            obs_dim = self.spec.obs_dim
        self.obs_dim = obs_dim
        self.act_dim = self.spec.act_dim
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.act_dim,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.num_envs, obs_dim), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.num_envs, self.act_dim), dtype=np.float32
        )

    def _encode(self, raw_obs: np.ndarray) -> np.ndarray:
        if self.use_rot6d:
            if self.kind == _rt_core.EnvKind.RoverPusher3D:
                return encode_rover_obs_np(raw_obs)
            if self.kind == _rt_core.EnvKind.HalTejasFlight3D:
                return encode_tejas_obs_np(raw_obs)
        return raw_obs

    def set_regime(self, regime: str, randomize: bool = True) -> None:
        self.core.set_physics_regime(make_regime_config(regime, randomize=randomize))

    def set_command_flag(self, flag_id: int, value: float, env_idx: int = -1) -> None:
        self.core.set_command_flag(int(env_idx), int(flag_id), float(value))

    def reset(self, seed: int = 42) -> tuple[np.ndarray, dict[str, Any]]:
        self.core.reset(int(seed))
        obs = self._encode(self._obs_raw_view).copy()
        return obs, {"raw_obs": self._obs_raw_view.copy()}

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        act_c = np.ascontiguousarray(actions, dtype=np.float32)
        if act_c.ndim == 1 and self.num_envs == 1:
            act_c = act_c[None, :]
        self.core.step(act_c)

        obs = self._encode(self._obs_raw_view).copy()
        rewards = self._reward_view.copy()
        terminated = self._terminated_view.astype(bool)
        truncated = self._truncated_view.astype(bool)

        info: dict[str, Any] = {}
        dones = terminated | truncated
        if np.any(dones):
            info["final_observation"] = self._encode(self._term_obs_raw_view).copy()
            info["final_raw_observation"] = self._term_obs_raw_view.copy()
        return obs, rewards, terminated, truncated, info

    def capture_snapshot(self, env_idx: int = 0) -> _rt_core.SceneSnapshot:
        return self.core.capture_snapshot(env_idx)

    @property
    def raw_obs_view(self) -> np.ndarray:
        """Direct zero-copy NumPy view into C++ observation buffer."""
        return self._obs_raw_view
