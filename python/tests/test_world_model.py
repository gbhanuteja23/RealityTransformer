import numpy as np
import torch

from rt_wm.envs.gym_wrapper import RTVectorEnv
from rt_wm.models.dynamics_ensemble import (
    ProbabilisticDynamicsEnsemble,
    WorldModelTrainConfig,
    train_world_model,
)
from rt_wm.models.residual_adapter import (
    ResidualPhysicsWorldModel,
    ResidualTrainConfig,
    train_residual_adapter,
)
from rt_wm.rl.mppi import MPPIConfig, MPPIPlanner
from rt_wm.rl.sac import collect_episodes


def test_world_model_mppi_and_residual_adapter():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(7)

    # Collect small Nominal CartPole3D dataset
    env_nom = RTVectorEnv("cartpole3d", num_envs=8, num_threads=4, regime="nominal")
    ds_nom, _ = collect_episodes(
        env_nom,
        lambda obs: rng.uniform(-1.0, 1.0, size=(obs.shape[0], 1)).astype(np.float32),
        target_transitions=1200,
        seed=11,
    )
    tr_nom, va_nom = ds_nom.train_val_split(val_frac=0.2, seed=11)

    wm = ProbabilisticDynamicsEnsemble(
        obs_dim=env_nom.obs_dim,
        act_dim=env_nom.act_dim,
        env_name="cartpole3d",
        ensemble_size=3,
        hidden_dim=64,
        num_layers=2,
    )
    hist = train_world_model(
        wm,
        tr_nom,
        va_nom,
        WorldModelTrainConfig(epochs=8, batch_size=128, rollout_horizon=3, seed=42),
        device=device,
    )
    assert hist["val_mse"][-1] < hist["val_mse"][0]

    # Verify MPPI planner produces bounded finite actions
    planner = MPPIPlanner(wm, MPPIConfig(horizon=8, num_samples=64, num_iters=1), device)
    obs0, _ = env_nom.reset(seed=99)
    act = planner.act(obs0[0])
    assert act.shape == (1,)
    assert np.all(np.isfinite(act))
    assert np.all(np.abs(act) <= 1.0 + 1e-6)

    # Verify ResidualPhysicsWorldModel starts identically equal to base_model
    res_wm = ResidualPhysicsWorldModel(wm, res_hidden_dim=32, res_layers=2).to(device)
    s_t = torch.as_tensor(obs0, dtype=torch.float32, device=device)
    a_t = torch.zeros((obs0.shape[0], 1), dtype=torch.float32, device=device)
    with torch.no_grad():
        base_next, base_std, base_r, base_d = wm(s_t, a_t)
        res_next, res_std, res_r, res_d = res_wm(s_t, a_t)
    torch.testing.assert_close(base_next, res_next, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(base_r, res_r, atol=1e-6, rtol=1e-5)

    # Verify Stage 2 residual fine-tuning improves Hi-Fi val MSE
    env_hifi = RTVectorEnv("cartpole3d", num_envs=8, num_threads=4, regime="high_fidelity", randomize=False)
    ds_hifi, _ = collect_episodes(
        env_hifi,
        lambda obs: rng.uniform(-1.0, 1.0, size=(obs.shape[0], 1)).astype(np.float32),
        target_transitions=600,
        seed=22,
    )
    tr_hi, va_hi = ds_hifi.train_val_split(val_frac=0.25, seed=22)
    res_hist = train_residual_adapter(
        res_wm,
        tr_hi,
        va_hi,
        ResidualTrainConfig(epochs=8, batch_size=64, rollout_horizon=3, seed=22),
        device=device,
    )
    assert res_hist["val_mse"][-1] <= res_hist["val_mse"][0]
