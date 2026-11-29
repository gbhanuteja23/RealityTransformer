from pathlib import Path

import torch

from rt_wm.models.dynamics_ensemble import ProbabilisticDynamicsEnsemble
from rt_wm.models.onnx_export import export_world_model_onnx
from rt_wm.models.residual_adapter import ResidualPhysicsWorldModel


def test_onnx_export_and_parity_base_and_residual(tmp_path: Path):
    base = ProbabilisticDynamicsEnsemble(
        obs_dim=34,
        act_dim=2,
        env_name="rover_pusher3d",
        ensemble_size=5,
        hidden_dim=64,
        num_layers=2,
    )
    res_base = export_world_model_onnx(
        base,
        tmp_path / "base_wm.onnx",
        obs_dim=34,
        act_dim=2,
        fixture_path=tmp_path / "base_fixture.npz",
        atol=1e-4,
    )
    assert res_base["max_abs_diff"] < 1e-4
    assert (tmp_path / "base_fixture.bin").exists()

    # Also test ResidualPhysicsWorldModel ONNX export (with non-zero residual weights)
    residual = ResidualPhysicsWorldModel(base, res_hidden_dim=48, res_layers=2)
    with torch.no_grad():
        residual.res_head.weight.normal_(0.0, 0.05)
        residual.res_head.bias.normal_(0.0, 0.02)

    res_hifi = export_world_model_onnx(
        residual,
        tmp_path / "hifi_wm.onnx",
        obs_dim=34,
        act_dim=2,
        fixture_path=tmp_path / "hifi_fixture.npz",
        atol=1e-4,
    )
    assert res_hifi["max_abs_diff"] < 1e-4
    assert (tmp_path / "hifi_fixture.bin").exists()
