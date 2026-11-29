"""Lightweight PyTorch Soft Actor-Critic (SAC) for continuous control & diverse rollout generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rt_wm.data.replay_buffer import Episode, TrajectoryDataset
from rt_wm.envs.gym_wrapper import RTVectorEnv


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), -5.0, 2.0)
        return mean, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        z = normal.rsample()
        action = torch.tanh(z)
        log_prob = normal.log_prob(z) - torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        det_action = torch.tanh(mean)
        return action, log_prob, det_action


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


class FlatReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.act = np.empty((capacity, act_dim), dtype=np.float32)
        self.rew = np.empty((capacity, 1), dtype=np.float32)
        self.next_obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.done = np.empty((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        done: np.ndarray,
    ) -> None:
        n = obs.shape[0]
        idx = (np.arange(n) + self.ptr) % self.capacity
        self.obs[idx] = obs
        self.act[idx] = act
        self.rew[idx, 0] = rew
        self.next_obs[idx] = next_obs
        self.done[idx, 0] = done
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int, device: torch.device, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=device),
            torch.as_tensor(self.act[idx], device=device),
            torch.as_tensor(self.rew[idx], device=device),
            torch.as_tensor(self.next_obs[idx], device=device),
            torch.as_tensor(self.done[idx], device=device),
        )


@dataclass
class SACConfig:
    total_env_steps: int = 80_000
    warmup_steps: int = 4_000
    batch_size: int = 256
    buffer_capacity: int = 150_000
    hidden_dim: int = 256
    lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    updates_per_vec_step: int = 2
    seed: int = 42


class SACAgent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: SACConfig, device: torch.device) -> None:
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.cfg = cfg
        self.device = device

        self.actor = SquashedGaussianActor(obs_dim, act_dim, cfg.hidden_dim).to(device)
        self.critic = TwinQCritic(obs_dim, act_dim, cfg.hidden_dim).to(device)
        self.critic_target = TwinQCritic(obs_dim, act_dim, cfg.hidden_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)

        self.target_entropy = -float(act_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        act, _, det_act = self.actor.sample(obs_t)
        chosen = det_act if deterministic else act
        return chosen.cpu().numpy().astype(np.float32)

    def update(self, buf: FlatReplayBuffer, rng: np.random.Generator) -> None:
        obs, act, rew, next_obs, done = buf.sample(self.cfg.batch_size, self.device, rng)

        with torch.no_grad():
            next_act, next_log_p, _ = self.actor.sample(next_obs)
            tq1, tq2 = self.critic_target(next_obs, next_act)
            min_tq = torch.min(tq1, tq2) - self.alpha.detach() * next_log_p
            target_q = rew + self.cfg.gamma * (1.0 - done) * min_tq

        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        new_act, log_p, _ = self.actor.sample(obs)
        pq1, pq2 = self.critic(obs, new_act)
        actor_loss = (self.alpha.detach() * log_p - torch.min(pq1, pq2)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (log_p + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.data.mul_(1.0 - self.cfg.tau).add_(self.cfg.tau * p.data)

    def save(self, path: str) -> None:
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])


def collect_episodes(
    env: RTVectorEnv,
    policy_fn: Callable[[np.ndarray], np.ndarray],
    target_transitions: int,
    seed: int = 1000,
) -> tuple[TrajectoryDataset, list[float]]:
    """Collect complete episodes from RTVectorEnv using any policy function."""
    ds = TrajectoryDataset(env.obs_dim, env.act_dim)
    obs, _ = env.reset(seed=seed)

    N = env.num_envs
    ep_obs = [[] for _ in range(N)]
    ep_act = [[] for _ in range(N)]
    ep_rew = [[] for _ in range(N)]
    ep_next = [[] for _ in range(N)]
    ep_done = [[] for _ in range(N)]
    ep_returns: list[float] = []
    running_ret = np.zeros(N, dtype=np.float64)

    collected = 0
    while collected < target_transitions:
        act = np.clip(policy_fn(obs), -1.0, 1.0).astype(np.float32)
        next_obs, rew, term, trunc, info = env.step(act)
        dones = term | trunc
        real_next = next_obs.copy()
        if "final_observation" in info:
            real_next[dones] = info["final_observation"][dones]

        for i in range(N):
            ep_obs[i].append(obs[i].copy())
            ep_act[i].append(act[i].copy())
            ep_rew[i].append(float(rew[i]))
            ep_next[i].append(real_next[i].copy())
            ep_done[i].append(1.0 if term[i] else 0.0)
            running_ret[i] += float(rew[i])
            if dones[i]:
                ds.add_episode(
                    Episode(
                        obs=np.asarray(ep_obs[i], dtype=np.float32),
                        actions=np.asarray(ep_act[i], dtype=np.float32),
                        rewards=np.asarray(ep_rew[i], dtype=np.float32),
                        next_obs=np.asarray(ep_next[i], dtype=np.float32),
                        dones=np.asarray(ep_done[i], dtype=np.float32),
                    )
                )
                collected += len(ep_obs[i])
                ep_returns.append(float(running_ret[i]))
                running_ret[i] = 0.0
                ep_obs[i].clear()
                ep_act[i].clear()
                ep_rew[i].clear()
                ep_next[i].clear()
                ep_done[i].clear()

        obs = next_obs

    return ds, ep_returns


def train_sac_and_collect(
    env: RTVectorEnv,
    cfg: SACConfig,
    device: torch.device,
) -> tuple[SACAgent, TrajectoryDataset, list[float]]:
    """Train SAC baseline while logging diverse (random + learning + trained) rollouts."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    agent = SACAgent(env.obs_dim, env.act_dim, cfg, device)
    buf = FlatReplayBuffer(cfg.buffer_capacity, env.obs_dim, env.act_dim)
    dataset = TrajectoryDataset(env.obs_dim, env.act_dim)

    obs, _ = env.reset(seed=cfg.seed)
    N = env.num_envs
    ep_obs = [[] for _ in range(N)]
    ep_act = [[] for _ in range(N)]
    ep_rew = [[] for _ in range(N)]
    ep_next = [[] for _ in range(N)]
    ep_done = [[] for _ in range(N)]
    running_ret = np.zeros(N, dtype=np.float64)
    all_returns: list[float] = []

    steps_done = 0
    while steps_done < cfg.total_env_steps:
        if steps_done < cfg.warmup_steps:
            act = rng.uniform(-1.0, 1.0, size=(N, env.act_dim)).astype(np.float32)
        else:
            act = agent.select_action(obs, deterministic=False)

        next_obs, rew, term, trunc, info = env.step(act)
        dones = term | trunc
        real_next = next_obs.copy()
        if "final_observation" in info:
            real_next[dones] = info["final_observation"][dones]

        buf.add_batch(obs, act, rew, real_next, term.astype(np.float32))

        for i in range(N):
            ep_obs[i].append(obs[i].copy())
            ep_act[i].append(act[i].copy())
            ep_rew[i].append(float(rew[i]))
            ep_next[i].append(real_next[i].copy())
            ep_done[i].append(1.0 if term[i] else 0.0)
            running_ret[i] += float(rew[i])
            if dones[i]:
                dataset.add_episode(
                    Episode(
                        obs=np.asarray(ep_obs[i], dtype=np.float32),
                        actions=np.asarray(ep_act[i], dtype=np.float32),
                        rewards=np.asarray(ep_rew[i], dtype=np.float32),
                        next_obs=np.asarray(ep_next[i], dtype=np.float32),
                        dones=np.asarray(ep_done[i], dtype=np.float32),
                    )
                )
                all_returns.append(float(running_ret[i]))
                running_ret[i] = 0.0
                ep_obs[i].clear()
                ep_act[i].clear()
                ep_rew[i].clear()
                ep_next[i].clear()
                ep_done[i].clear()

        obs = next_obs
        steps_done += N

        if steps_done >= cfg.warmup_steps and buf.size >= cfg.batch_size:
            for _ in range(cfg.updates_per_vec_step):
                agent.update(buf, rng)

    return agent, dataset, all_returns
