"""Vectorized K-Member Probabilistic Dynamics Ensemble World Model (MLP & GRU).

Predicts state deltas (with continuous 6D rotation manifold projection), calibrated
aleatoric log-variance, epistemic uncertainty via ensemble disagreement, scalar reward,
and termination probability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rt_wm.data.replay_buffer import RunningNormalizer, TrajectoryDataset
from rt_wm.data.rotation6d import normalize_env_state_torch


class EnsembleLinear(nn.Module):
    """Parallel K-member linear layer using batched matrix multiply (single CUDA kernel)."""

    def __init__(self, ensemble_size: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.ensemble_size = ensemble_size
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_features)
        with torch.no_grad():
            self.weight.uniform_(-bound, bound)
            self.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [K, B, in_features] -> [K, B, out_features]
        return torch.bmm(x, self.weight) + self.bias


class ProbabilisticDynamicsEnsemble(nn.Module):
    """K-member probabilistic state-space World Model: (s_t, a_t) -> (Δs, log_var, r, done)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        env_name: str = "cartpole3d",
        ensemble_size: int = 5,
        hidden_dim: int = 256,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.env_name = env_name
        self.ensemble_size = ensemble_size
        self.hidden_dim = hidden_dim

        # Embedded input/output normalization buffers (exported directly into ONNX!)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.register_buffer("delta_mean", torch.zeros(obs_dim))
        self.register_buffer("delta_std", torch.ones(obs_dim))

        layers: list[nn.Module] = []
        in_d = obs_dim + act_dim
        for _ in range(num_layers):
            layers.append(EnsembleLinear(ensemble_size, in_d, hidden_dim))
            in_d = hidden_dim
        self.trunk = nn.ModuleList(layers)

        # Output per member: [delta_mean (obs_dim), delta_logvar (obs_dim), reward (1), done_logit (1)]
        self.out_dim = 2 * obs_dim + 2
        self.head = EnsembleLinear(ensemble_size, hidden_dim, self.out_dim)

        # Smooth learnable log-variance bounds (PETS / MBPO practice)
        self.max_logvar = nn.Parameter(torch.full((1, 1, obs_dim), 0.5))
        self.min_logvar = nn.Parameter(torch.full((1, 1, obs_dim), -10.0))

    def set_normalizer(self, normalizer: RunningNormalizer) -> None:
        with torch.no_grad():
            self.obs_mean.copy_(torch.as_tensor(normalizer.obs_mean, dtype=torch.float32))
            self.obs_std.copy_(torch.as_tensor(normalizer.obs_std, dtype=torch.float32))
            self.delta_mean.copy_(torch.as_tensor(normalizer.delta_mean, dtype=torch.float32))
            self.delta_std.copy_(torch.as_tensor(normalizer.delta_std, dtype=torch.float32))

    def forward_members(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning raw per-member predictions.

        Args:
            state: [B, obs_dim] or [K, B, obs_dim]
            action: [B, act_dim] or [K, B, act_dim]

        Returns:
            delta_norm_mean: [K, B, obs_dim] (normalized delta space)
            delta_logvar:    [K, B, obs_dim]
            reward:          [K, B, 1]
            done_logit:      [K, B, 1]
        """
        if state.ndim == 2:
            state = state.unsqueeze(0).expand(self.ensemble_size, -1, -1)
        if action.ndim == 2:
            action = action.unsqueeze(0).expand(self.ensemble_size, -1, -1)

        s_norm = (state - self.obs_mean) / self.obs_std
        h = torch.cat([s_norm, action], dim=-1)
        for layer in self.trunk:
            h = F.silu(layer(h))
        out = self.head(h)

        delta_norm_mean = out[..., : self.obs_dim]
        raw_logvar = out[..., self.obs_dim : 2 * self.obs_dim]
        logvar = self.max_logvar - F.softplus(self.max_logvar - raw_logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)

        reward = out[..., 2 * self.obs_dim : 2 * self.obs_dim + 1]
        done_logit = out[..., 2 * self.obs_dim + 1 : 2 * self.obs_dim + 2]
        return delta_norm_mean, logvar, reward, done_logit

    def predict_members(
        self, state: torch.Tensor, action: torch.Tensor, sample: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict next state in physical SI units per ensemble member [K, B, ...]."""
        delta_norm_mean, logvar, reward, done_logit = self.forward_members(state, action)
        if sample:
            std = torch.exp(0.5 * logvar)
            delta_norm = delta_norm_mean + std * torch.randn_like(delta_norm_mean)
        else:
            delta_norm = delta_norm_mean

        delta = delta_norm * self.delta_std + self.delta_mean
        base_s = state.unsqueeze(0) if state.ndim == 2 else state
        next_s = normalize_env_state_torch(base_s + delta, self.env_name)
        return next_s, logvar, reward, torch.sigmoid(done_logit)

    def forward(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministic ONNX-friendly forward: aggregates K members into mean & epistemic std.

        Inputs:
            state:  [B, obs_dim]
            action: [B, act_dim]
        Outputs:
            next_state_mean:         [B, obs_dim]
            next_state_epistemic_std:[B, obs_dim]
            pred_reward:             [B, 1]
            pred_done_prob:          [B, 1]
        """
        next_s, _logvar, reward, done_prob = self.predict_members(state, action, sample=False)
        next_mean = next_s.mean(dim=0)
        next_mean = normalize_env_state_torch(next_mean, self.env_name)
        epistemic_std = next_s.std(dim=0, unbiased=False)
        rew_mean = reward.mean(dim=0)
        done_mean = done_prob.mean(dim=0)
        return next_mean, epistemic_std, rew_mean, done_mean

    @torch.no_grad()
    def rollout_deterministic(
        self, initial_state: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Autoregressive open-loop rollout over [B, H, act_dim].

        Returns:
            pred_states:   [B, H, obs_dim]
            epistemic_std: [B, H, obs_dim]
            pred_rewards:  [B, H]
        """
        B, H, _ = actions.shape
        curr = initial_state
        states_out = []
        stds_out = []
        rews_out = []
        for t in range(H):
            curr, epi_std, rew, _ = self.forward(curr, actions[:, t])
            states_out.append(curr)
            stds_out.append(epi_std)
            rews_out.append(rew.squeeze(-1))
        return (
            torch.stack(states_out, dim=1),
            torch.stack(stds_out, dim=1),
            torch.stack(rews_out, dim=1),
        )


@dataclass
class WorldModelTrainConfig:
    epochs: int = 40
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    rollout_horizon: int = 5
    rollout_weight: float = 0.5
    reward_weight: float = 1.0
    done_weight: float = 0.5
    var_bound_weight: float = 0.01
    seed: int = 42


def train_world_model(
    model: ProbabilisticDynamicsEnsemble,
    train_ds: TrajectoryDataset,
    val_ds: TrajectoryDataset,
    cfg: WorldModelTrainConfig,
    device: torch.device,
) -> dict[str, list[float]]:
    """Train K-member probabilistic ensemble with Gaussian NLL + multi-step rollout consistency."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    flat_tr = train_ds.flat_arrays()
    norm = RunningNormalizer(model.obs_dim, model.act_dim).fit(flat_tr["obs"], flat_tr["next_obs"])
    model.set_normalizer(norm)
    model.to(device)

    obs_tr = torch.as_tensor(flat_tr["obs"], dtype=torch.float32, device=device)
    act_tr = torch.as_tensor(flat_tr["actions"], dtype=torch.float32, device=device)
    rew_tr = torch.as_tensor(flat_tr["rewards"], dtype=torch.float32, device=device)
    next_tr = torch.as_tensor(flat_tr["next_obs"], dtype=torch.float32, device=device)
    done_tr = torch.as_tensor(flat_tr["dones"], dtype=torch.float32, device=device)

    flat_va = val_ds.flat_arrays()
    obs_va = torch.as_tensor(flat_va["obs"], dtype=torch.float32, device=device)
    act_va = torch.as_tensor(flat_va["actions"], dtype=torch.float32, device=device)
    rew_va = torch.as_tensor(flat_va["rewards"], dtype=torch.float32, device=device)
    next_va = torch.as_tensor(flat_va["next_obs"], dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.1)

    n_train = obs_tr.shape[0]
    K = model.ensemble_size
    history: dict[str, list[float]] = {"train_loss": [], "val_mse": [], "val_nll": []}

    for epoch in range(cfg.epochs):
        model.train()
        # Bootstrap independent permutations per ensemble member for genuine epistemic diversity
        perms = torch.stack([torch.randperm(n_train, device=device) for _ in range(K)], dim=0)
        epoch_losses: list[float] = []

        for start in range(0, n_train, cfg.batch_size):
            idx = perms[:, start : start + cfg.batch_size]
            if idx.shape[1] < 8:
                continue

            s_b = obs_tr[idx]       # [K, B, obs_dim]
            a_b = act_tr[idx]       # [K, B, act_dim]
            r_b = rew_tr[idx].unsqueeze(-1)     # [K, B, 1]
            ns_b = next_tr[idx]     # [K, B, obs_dim]
            d_b = done_tr[idx].unsqueeze(-1)    # [K, B, 1]

            target_delta_norm = ((ns_b - s_b) - model.delta_mean) / model.delta_std
            pred_mean, logvar, pred_r, pred_d_logit = model.forward_members(s_b, a_b)

            inv_var = torch.exp(-logvar)
            nll = 0.5 * (((pred_mean - target_delta_norm) ** 2) * inv_var + logvar).mean()
            rew_loss = F.mse_loss(pred_r, r_b)
            done_loss = F.binary_cross_entropy_with_logits(pred_d_logit, d_b)
            bound_loss = cfg.var_bound_weight * (model.max_logvar.sum() - model.min_logvar.sum())

            loss = nll + cfg.reward_weight * rew_loss + cfg.done_weight * done_loss + bound_loss

            # Multi-step autoregressive consistency loss (activated after warmup epochs)
            if cfg.rollout_horizon > 1 and epoch >= max(2, cfg.epochs // 5):
                H = min(cfg.rollout_horizon, 2 + (epoch * cfg.rollout_horizon) // cfg.epochs)
                try:
                    seq = train_ds.sample_sequences(min(64, cfg.batch_size // 2), H, rng)
                    s_seq = torch.as_tensor(seq["obs"], dtype=torch.float32, device=device)
                    a_seq = torch.as_tensor(seq["actions"], dtype=torch.float32, device=device)
                    ns_seq = torch.as_tensor(seq["next_obs"], dtype=torch.float32, device=device)
                    d_seq = torch.as_tensor(seq["dones"], dtype=torch.float32, device=device)

                    curr = s_seq[:, 0].unsqueeze(0).expand(K, -1, -1)
                    mask = torch.ones((1, s_seq.shape[0], 1), device=device)
                    roll_loss = torch.tensor(0.0, device=device)
                    for t in range(H):
                        curr, _, _, _ = model.predict_members(curr, a_seq[:, t], sample=False)
                        err = ((curr - ns_seq[:, t].unsqueeze(0)) / model.delta_std) ** 2
                        roll_loss = roll_loss + (err * mask).mean()
                        mask = mask * (1.0 - d_seq[:, t].view(1, -1, 1))
                    loss = loss + cfg.rollout_weight * (roll_loss / H)
                except ValueError:
                    pass

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            epoch_losses.append(float(loss.item()))

        scheduler.step()

        model.eval()
        with torch.no_grad():
            target_va = ((next_va - obs_va) - model.delta_mean) / model.delta_std
            pm_va, lv_va, pr_va, _ = model.forward_members(obs_va, act_va)
            va_nll = float(
                (0.5 * (((pm_va - target_va.unsqueeze(0)) ** 2) * torch.exp(-lv_va) + lv_va)).mean().item()
            )
            pred_next_va, _, _, _ = model.forward(obs_va, act_va)
            va_mse = float(F.mse_loss(pred_next_va, next_va).item())

        history["train_loss"].append(float(np.mean(epoch_losses)) if epoch_losses else 0.0)
        history["val_mse"].append(va_mse)
        history["val_nll"].append(va_nll)

    return history
