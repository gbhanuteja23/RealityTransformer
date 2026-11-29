"""Stage 2 Residual Physics World Model Adapter (f_hi_fi = f_base_frozen + f_res).

Adapts a frozen Stage 1 Nominal World Model to High-Fidelity physics regimes
(multi-substep solver, nonlinear drag/friction, slope, domain randomization)
using a compact zero-initialized residual ensemble trained on a small hi-fi budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rt_wm.data.replay_buffer import TrajectoryDataset
from rt_wm.data.rotation6d import normalize_env_state_torch
from rt_wm.models.dynamics_ensemble import EnsembleLinear, ProbabilisticDynamicsEnsemble


class ResidualPhysicsWorldModel(nn.Module):
    """Wraps a frozen Stage 1 ensemble with a trainable zero-initialized residual ensemble."""

    def __init__(
        self,
        base_model: ProbabilisticDynamicsEnsemble,
        res_hidden_dim: int = 128,
        res_layers: int = 2,
    ) -> None:
        super().__init__()
        self.base = base_model
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.base.eval()

        self.obs_dim = base_model.obs_dim
        self.act_dim = base_model.act_dim
        self.env_name = base_model.env_name
        self.ensemble_size = base_model.ensemble_size

        # Residual network sees (s_norm, a, base_delta_norm) to predict physical discrepancy
        in_d = self.obs_dim + self.act_dim + self.obs_dim
        trunk: list[nn.Module] = []
        for _ in range(res_layers):
            trunk.append(EnsembleLinear(self.ensemble_size, in_d, res_hidden_dim))
            in_d = res_hidden_dim
        self.res_trunk = nn.ModuleList(trunk)

        # Residual output: [res_delta_norm (obs_dim), res_logvar_shift (obs_dim), res_reward (1)]
        self.res_head = EnsembleLinear(self.ensemble_size, res_hidden_dim, 2 * self.obs_dim + 1)
        # Zero-initialize head so Stage 2 starts identically equal to Stage 1 base model!
        with torch.no_grad():
            self.res_head.weight.zero_()
            self.res_head.bias.zero_()

    def forward_members(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if state.ndim == 2:
            state = state.unsqueeze(0).expand(self.ensemble_size, -1, -1)
        if action.ndim == 2:
            action = action.unsqueeze(0).expand(self.ensemble_size, -1, -1)

        with torch.no_grad():
            base_delta_norm, base_logvar, base_reward, base_done_logit = self.base.forward_members(
                state, action
            )

        s_norm = (state - self.base.obs_mean) / self.base.obs_std
        h = torch.cat([s_norm, action, base_delta_norm], dim=-1)
        for layer in self.res_trunk:
            h = F.silu(layer(h))
        res_out = self.res_head(h)

        res_delta_norm = res_out[..., : self.obs_dim]
        res_lv_shift = torch.clamp(res_out[..., self.obs_dim : 2 * self.obs_dim], -3.0, 3.0)
        res_reward = res_out[..., 2 * self.obs_dim : 2 * self.obs_dim + 1]

        total_delta_norm = base_delta_norm + res_delta_norm
        total_logvar = torch.clamp(base_logvar + res_lv_shift, -10.0, 1.0)
        total_reward = base_reward + res_reward
        return total_delta_norm, total_logvar, total_reward, base_done_logit

    def predict_members(
        self, state: torch.Tensor, action: torch.Tensor, sample: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        delta_norm_mean, logvar, reward, done_logit = self.forward_members(state, action)
        if sample:
            delta_norm = delta_norm_mean + torch.exp(0.5 * logvar) * torch.randn_like(delta_norm_mean)
        else:
            delta_norm = delta_norm_mean
        delta = delta_norm * self.base.delta_std + self.base.delta_mean
        base_s = state.unsqueeze(0) if state.ndim == 2 else state
        next_s = normalize_env_state_torch(base_s + delta, self.env_name)
        return next_s, logvar, reward, torch.sigmoid(done_logit)

    def forward(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministic ONNX-exportable interface identical to ProbabilisticDynamicsEnsemble."""
        next_s, _logvar, reward, done_prob = self.predict_members(state, action, sample=False)
        next_mean = normalize_env_state_torch(next_s.mean(dim=0), self.env_name)
        epistemic_std = next_s.std(dim=0, unbiased=False)
        return next_mean, epistemic_std, reward.mean(dim=0), done_prob.mean(dim=0)

    @torch.no_grad()
    def rollout_deterministic(
        self, initial_state: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, H, _ = actions.shape
        curr = initial_state
        states_out, stds_out, rews_out = [], [], []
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
class ResidualTrainConfig:
    epochs: int = 45
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    rollout_horizon: int = 5
    rollout_weight: float = 0.6
    reward_weight: float = 1.0
    seed: int = 101


def train_residual_adapter(
    model: ResidualPhysicsWorldModel,
    train_ds: TrajectoryDataset,
    val_ds: TrajectoryDataset,
    cfg: ResidualTrainConfig,
    device: torch.device,
) -> dict[str, list[float]]:
    """Fine-tune only the residual adapter on High-Fidelity physics trajectories."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model.to(device)
    model.base.eval()

    flat_tr = train_ds.flat_arrays()
    obs_tr = torch.as_tensor(flat_tr["obs"], dtype=torch.float32, device=device)
    act_tr = torch.as_tensor(flat_tr["actions"], dtype=torch.float32, device=device)
    rew_tr = torch.as_tensor(flat_tr["rewards"], dtype=torch.float32, device=device)
    next_tr = torch.as_tensor(flat_tr["next_obs"], dtype=torch.float32, device=device)
    done_tr = torch.as_tensor(flat_tr["dones"], dtype=torch.float32, device=device)

    flat_va = val_ds.flat_arrays()
    obs_va = torch.as_tensor(flat_va["obs"], dtype=torch.float32, device=device)
    act_va = torch.as_tensor(flat_va["actions"], dtype=torch.float32, device=device)
    next_va = torch.as_tensor(flat_va["next_obs"], dtype=torch.float32, device=device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.1)

    K = model.ensemble_size
    n_train = obs_tr.shape[0]
    history: dict[str, list[float]] = {"train_loss": [], "val_mse": []}

    for epoch in range(cfg.epochs):
        model.train()
        model.base.eval()
        perms = torch.stack([torch.randperm(n_train, device=device) for _ in range(K)], dim=0)
        losses: list[float] = []

        for start in range(0, n_train, cfg.batch_size):
            idx = perms[:, start : start + cfg.batch_size]
            if idx.shape[1] < 8:
                continue

            s_b = obs_tr[idx]
            a_b = act_tr[idx]
            r_b = rew_tr[idx].unsqueeze(-1)
            ns_b = next_tr[idx]

            target_delta_norm = ((ns_b - s_b) - model.base.delta_mean) / model.base.delta_std
            pred_mean, logvar, pred_r, _ = model.forward_members(s_b, a_b)

            inv_var = torch.exp(-logvar)
            nll = 0.5 * (((pred_mean - target_delta_norm) ** 2) * inv_var + logvar).mean()
            rew_loss = F.mse_loss(pred_r, r_b)
            loss = nll + cfg.reward_weight * rew_loss

            if cfg.rollout_horizon > 1 and epoch >= 4:
                H = min(cfg.rollout_horizon, 2 + (epoch * cfg.rollout_horizon) // cfg.epochs)
                try:
                    seq = train_ds.sample_sequences(min(48, cfg.batch_size // 2), H, rng)
                    s_seq = torch.as_tensor(seq["obs"], dtype=torch.float32, device=device)
                    a_seq = torch.as_tensor(seq["actions"], dtype=torch.float32, device=device)
                    ns_seq = torch.as_tensor(seq["next_obs"], dtype=torch.float32, device=device)
                    d_seq = torch.as_tensor(seq["dones"], dtype=torch.float32, device=device)

                    curr = s_seq[:, 0].unsqueeze(0).expand(K, -1, -1)
                    mask = torch.ones((1, s_seq.shape[0], 1), device=device)
                    roll_loss = torch.tensor(0.0, device=device)
                    for t in range(H):
                        curr, _, _, _ = model.predict_members(curr, a_seq[:, t], sample=False)
                        err = ((curr - ns_seq[:, t].unsqueeze(0)) / model.base.delta_std) ** 2
                        roll_loss = roll_loss + (err * mask).mean()
                        mask = mask * (1.0 - d_seq[:, t].view(1, -1, 1))
                    loss = loss + cfg.rollout_weight * (roll_loss / H)
                except ValueError:
                    pass

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=3.0)
            opt.step()
            losses.append(float(loss.item()))

        scheduler.step()
        model.eval()
        with torch.no_grad():
            pred_next_va, _, _, _ = model.forward(obs_va, act_va)
            va_mse = float(F.mse_loss(pred_next_va, next_va).item())
        history["train_loss"].append(float(np.mean(losses)) if losses else 0.0)
        history["val_mse"].append(va_mse)

    return history
