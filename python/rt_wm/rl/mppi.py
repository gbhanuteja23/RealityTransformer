"""GPU-Batched MPPI (Model Predictive Path Integral) Planner over Probabilistic World Models.

Plans directly through imagined ensemble rollouts on the RTX 5060, maximizing
uncertainty-penalized expected return:
    J(tau) = sum_t gamma^t * (E_k[r_t^k] - beta * EpistemicStd_k[s_{t+1}^k])
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch


class WorldModelProtocol(Protocol):
    obs_dim: int
    act_dim: int
    ensemble_size: int

    def predict_members(
        self, state: torch.Tensor, action: torch.Tensor, sample: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...


@dataclass
class MPPIConfig:
    horizon: int = 18
    num_samples: int = 512
    num_iters: int = 2
    temperature: float = 0.5
    noise_sigma: float = 0.45
    gamma: float = 0.99
    uncertainty_penalty: float = 0.15
    terminal_penalty: float = 5.0


class MPPIPlanner:
    """Receding-horizon MPPI controller backed by a learned World Model ensemble."""

    def __init__(self, model: WorldModelProtocol, cfg: MPPIConfig, device: torch.device) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device
        self.act_dim = model.act_dim
        self.plan_mean = torch.zeros((cfg.horizon, self.act_dim), dtype=torch.float32, device=device)

    def reset(self) -> None:
        self.plan_mean.zero_()

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Compute optimal next action [act_dim] from current observation [obs_dim]."""
        cfg = self.cfg
        H, M, A = cfg.horizon, cfg.num_samples, self.act_dim
        K = self.model.ensemble_size

        state_0 = torch.as_tensor(obs, dtype=torch.float32, device=self.device).view(1, -1)
        state_init = state_0.unsqueeze(0).expand(K, M, -1).clone()

        mean = self.plan_mean.clone()
        sigma = cfg.noise_sigma

        for _ in range(cfg.num_iters):
            noise = torch.randn((M, H, A), device=self.device) * sigma
            # Keep first particle as noiseless mean sequence for stability
            noise[0].zero_()
            cand_actions = torch.clamp(mean.unsqueeze(0) + noise, -1.0, 1.0)  # [M, H, A]

            curr = state_init
            returns = torch.zeros(M, device=self.device)
            alive = torch.ones(M, device=self.device)
            discount = 1.0

            for t in range(H):
                act_t = cand_actions[:, t, :]  # [M, A]
                next_s, _lv, rew_k, done_k = self.model.predict_members(curr, act_t, sample=False)
                # rew_k: [K, M, 1], done_k: [K, M, 1], next_s: [K, M, obs_dim]
                rew_mean = rew_k.squeeze(-1).mean(dim=0)  # [M]
                done_prob = done_k.squeeze(-1).mean(dim=0)  # [M]
                epi_std = next_s.std(dim=0, unbiased=False).mean(dim=-1)  # [M]

                step_score = rew_mean - cfg.uncertainty_penalty * epi_std - cfg.terminal_penalty * done_prob
                returns = returns + discount * alive * step_score
                alive = alive * torch.clamp(1.0 - done_prob, min=0.0)
                discount *= cfg.gamma
                curr = next_s

            # MPPI softmax weighting
            max_r = returns.max()
            weights = torch.softmax((returns - max_r) / max(cfg.temperature, 1e-4), dim=0)
            mean = torch.einsum("m,mha->ha", weights, cand_actions)
            sigma *= 0.7

        action_out = torch.clamp(mean[0], -1.0, 1.0)
        # Warm-start next step by shifting planned action sequence forward by 1
        self.plan_mean[:-1] = mean[1:]
        self.plan_mean[-1].zero_()
        return action_out.cpu().numpy().astype(np.float32)
