"""Trajectory buffer, sequence window sampler, and running state normalizer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


class RunningNormalizer:
    """Computes and stores per-dimension mean/std for observations and state deltas."""

    def __init__(self, obs_dim: int, act_dim: int, eps: float = 1e-5) -> None:
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.eps = eps
        self.obs_mean = np.zeros(obs_dim, dtype=np.float32)
        self.obs_std = np.ones(obs_dim, dtype=np.float32)
        self.delta_mean = np.zeros(obs_dim, dtype=np.float32)
        self.delta_std = np.ones(obs_dim, dtype=np.float32)

    def fit(self, obs: np.ndarray, next_obs: np.ndarray) -> "RunningNormalizer":
        delta = next_obs - obs
        self.obs_mean = obs.mean(axis=0).astype(np.float32)
        self.obs_std = np.maximum(obs.std(axis=0), 1e-2).astype(np.float32)
        self.delta_mean = delta.mean(axis=0).astype(np.float32)
        self.delta_std = np.maximum(delta.std(axis=0), 1e-3).astype(np.float32)
        return self

    def to_tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "obs_mean": torch.as_tensor(self.obs_mean, dtype=torch.float32, device=device),
            "obs_std": torch.as_tensor(self.obs_std, dtype=torch.float32, device=device),
            "delta_mean": torch.as_tensor(self.delta_mean, dtype=torch.float32, device=device),
            "delta_std": torch.as_tensor(self.delta_std, dtype=torch.float32, device=device),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "obs_mean": self.obs_mean,
            "obs_std": self.obs_std,
            "delta_mean": self.delta_mean,
            "delta_std": self.delta_std,
        }

    @classmethod
    def from_state_dict(cls, d: dict[str, Any]) -> "RunningNormalizer":
        norm = cls(int(d["obs_dim"]), int(d["act_dim"]))
        norm.obs_mean = np.asarray(d["obs_mean"], dtype=np.float32)
        norm.obs_std = np.asarray(d["obs_std"], dtype=np.float32)
        norm.delta_mean = np.asarray(d["delta_mean"], dtype=np.float32)
        norm.delta_std = np.asarray(d["delta_std"], dtype=np.float32)
        return norm


@dataclass
class Episode:
    obs: np.ndarray       # [T, obs_dim]
    actions: np.ndarray   # [T, act_dim]
    rewards: np.ndarray   # [T]
    next_obs: np.ndarray  # [T, obs_dim]
    dones: np.ndarray     # [T] float32 (1.0 if terminated, 0.0 otherwise)


class TrajectoryDataset:
    """Stores complete episodes for both 1-step transition and H-step sequence sampling."""

    def __init__(self, obs_dim: int, act_dim: int) -> None:
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.episodes: list[Episode] = []
        self._flat_cache: dict[str, np.ndarray] | None = None

    def add_episode(self, ep: Episode) -> None:
        if len(ep.obs) == 0:
            return
        self.episodes.append(ep)
        self._flat_cache = None

    @property
    def num_transitions(self) -> int:
        return sum(len(ep.obs) for ep in self.episodes)

    def flat_arrays(self) -> dict[str, np.ndarray]:
        if self._flat_cache is None:
            if not self.episodes:
                raise ValueError("TrajectoryDataset is empty")
            self._flat_cache = {
                "obs": np.concatenate([e.obs for e in self.episodes], axis=0).astype(np.float32),
                "actions": np.concatenate([e.actions for e in self.episodes], axis=0).astype(np.float32),
                "rewards": np.concatenate([e.rewards for e in self.episodes], axis=0).astype(np.float32),
                "next_obs": np.concatenate([e.next_obs for e in self.episodes], axis=0).astype(np.float32),
                "dones": np.concatenate([e.dones for e in self.episodes], axis=0).astype(np.float32),
            }
        return self._flat_cache

    def sample_sequences(
        self, batch_size: int, horizon: int, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        valid = [ep for ep in self.episodes if len(ep.obs) >= horizon]
        if not valid:
            raise ValueError(f"No episodes long enough for horizon={horizon}")

        weights = np.array([len(ep.obs) - horizon + 1 for ep in valid], dtype=np.float64)
        probs = weights / weights.sum()
        ep_indices = rng.choice(len(valid), size=batch_size, p=probs)

        obs_seq = np.empty((batch_size, horizon, self.obs_dim), dtype=np.float32)
        act_seq = np.empty((batch_size, horizon, self.act_dim), dtype=np.float32)
        rew_seq = np.empty((batch_size, horizon), dtype=np.float32)
        next_obs_seq = np.empty((batch_size, horizon, self.obs_dim), dtype=np.float32)
        done_seq = np.empty((batch_size, horizon), dtype=np.float32)

        for b, ep_i in enumerate(ep_indices):
            ep = valid[ep_i]
            start = int(rng.integers(0, len(ep.obs) - horizon + 1))
            end = start + horizon
            obs_seq[b] = ep.obs[start:end]
            act_seq[b] = ep.actions[start:end]
            rew_seq[b] = ep.rewards[start:end]
            next_obs_seq[b] = ep.next_obs[start:end]
            done_seq[b] = ep.dones[start:end]

        return {
            "obs": obs_seq,
            "actions": act_seq,
            "rewards": rew_seq,
            "next_obs": next_obs_seq,
            "dones": done_seq,
        }

    def train_val_split(
        self, val_frac: float = 0.15, seed: int = 42
    ) -> tuple["TrajectoryDataset", "TrajectoryDataset"]:
        rng = np.random.default_rng(seed)
        idx = np.arange(len(self.episodes))
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_frac)))
        val_ds = TrajectoryDataset(self.obs_dim, self.act_dim)
        train_ds = TrajectoryDataset(self.obs_dim, self.act_dim)
        for i in idx[:n_val]:
            val_ds.add_episode(self.episodes[int(i)])
        for i in idx[n_val:]:
            train_ds.add_episode(self.episodes[int(i)])
        return train_ds, val_ds

    def save_npz(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        flat = self.flat_arrays()
        lengths = np.array([len(e.obs) for e in self.episodes], dtype=np.int32)
        np.savez_compressed(
            path,
            obs_dim=np.array([self.obs_dim], dtype=np.int32),
            act_dim=np.array([self.act_dim], dtype=np.int32),
            lengths=lengths,
            **flat,
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "TrajectoryDataset":
        data = np.load(path)
        ds = cls(int(data["obs_dim"][0]), int(data["act_dim"][0]))
        obs = data["obs"]
        actions = data["actions"]
        rewards = data["rewards"]
        next_obs = data["next_obs"]
        dones = data["dones"]
        offset = 0
        for L in data["lengths"]:
            end = offset + int(L)
            ds.add_episode(
                Episode(
                    obs=obs[offset:end].copy(),
                    actions=actions[offset:end].copy(),
                    rewards=rewards[offset:end].copy(),
                    next_obs=next_obs[offset:end].copy(),
                    dones=dones[offset:end].copy(),
                )
            )
            offset = end
        return ds
