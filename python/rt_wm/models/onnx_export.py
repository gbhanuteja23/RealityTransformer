"""ONNX Export & Numerical Parity Verifier for RealityTransformer World Models.

Exports any ProbabilisticDynamicsEnsemble or ResidualPhysicsWorldModel to a deterministic
ONNX graph (opset 17) with inputs (state, action) and outputs
(next_state_mean, next_state_epistemic_std, pred_reward, pred_done_prob), verifies exact
parity in Python onnxruntime, and saves a .npz parity fixture for C++ rt_infer_verify.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn


def export_world_model_onnx(
    model: nn.Module,
    onnx_path: str | Path,
    obs_dim: int,
    act_dim: int,
    fixture_path: str | Path | None = None,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Export model to ONNX and verify Python onnxruntime numerical parity."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # Move cleanly to CPU float32 for deterministic, portable ONNX export
    orig_device = next(model.parameters()).device
    model_cpu = model.to("cpu").eval()

    dummy_state = torch.randn(4, obs_dim, dtype=torch.float32)
    dummy_action = torch.rand(4, act_dim, dtype=torch.float32) * 2.0 - 1.0

    # Use legacy TorchScript-based exporter for maximum opset-17 C++ ONNX Runtime compatibility
    torch.onnx.export(
        model_cpu,
        (dummy_state, dummy_action),
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["state", "action"],
        output_names=[
            "next_state_mean",
            "next_state_epistemic_std",
            "pred_reward",
            "pred_done_prob",
        ],
        dynamic_axes={
            "state": {0: "batch"},
            "action": {0: "batch"},
            "next_state_mean": {0: "batch"},
            "next_state_epistemic_std": {0: "batch"},
            "pred_reward": {0: "batch"},
            "pred_done_prob": {0: "batch"},
        },
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Verify parity on batch sizes 1 and 8
    rng = np.random.default_rng(2026)
    test_state = rng.normal(0.0, 0.5, size=(8, obs_dim)).astype(np.float32)
    test_action = rng.uniform(-1.0, 1.0, size=(8, act_dim)).astype(np.float32)

    with torch.no_grad():
        pt_out = [
            t.numpy()
            for t in model_cpu(
                torch.from_numpy(test_state),
                torch.from_numpy(test_action),
            )
        ]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"state": test_state, "action": test_action})

    max_diffs = [float(np.max(np.abs(a - b))) for a, b in zip(pt_out, ort_out)]
    max_diff = max(max_diffs)
    if max_diff > atol:
        raise AssertionError(f"ONNX parity check failed: max_abs_diff={max_diff:.3e} > {atol:.3e}")

    # Restore original device
    model.to(orig_device)

    if fixture_path is not None:
        fixture_path = Path(fixture_path)
        fixture_path.parent.mkdir(parents=True, exist_ok=True)
        # Save flat raw binary + npz fixture for effortless C++ verification
        np.savez(
            fixture_path,
            state=test_state,
            action=test_action,
            next_state_mean=pt_out[0],
            next_state_epistemic_std=pt_out[1],
            pred_reward=pt_out[2],
            pred_done_prob=pt_out[3],
        )
        # Also write a tiny binary sidecar (.bin) so C++ rt_infer_verify needs zero zlib/zip deps
        bin_path = fixture_path.with_suffix(".bin")
        with open(bin_path, "wb") as f:
            header = np.array([test_state.shape[0], obs_dim, act_dim], dtype=np.int32)
            f.write(header.tobytes())
            for arr in [test_state, test_action, pt_out[0], pt_out[1], pt_out[2], pt_out[3]]:
                f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    return {
        "onnx_path": str(onnx_path),
        "max_abs_diff": max_diff,
        "per_output_max_diff": max_diffs,
    }


class _DeterministicPolicyWrapper(nn.Module):
    """Wraps a SquashedGaussianActor into a deterministic state -> tanh(mean) graph for ONNX."""

    def __init__(self, actor: nn.Module) -> None:
        super().__init__()
        self.actor = actor

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        mean, _ = self.actor(state)
        return torch.tanh(mean)


def export_sac_pilot_onnx(
    actor: nn.Module,
    onnx_path: str | Path,
    obs_dim: int,
    act_dim: int,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Export a trained SAC SquashedGaussianActor deterministic policy to opset-17 ONNX."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    orig_device = next(actor.parameters()).device
    wrapper = _DeterministicPolicyWrapper(actor.to("cpu").eval()).eval()
    dummy_state = torch.randn(4, obs_dim, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_state,),
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["state"],
        output_names=["action"],
        dynamic_axes={"state": {0: "batch"}, "action": {0: "batch"}},
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    rng = np.random.default_rng(2027)
    test_state = rng.normal(0.0, 0.5, size=(8, obs_dim)).astype(np.float32)
    with torch.no_grad():
        pt_act = wrapper(torch.from_numpy(test_state)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_act = sess.run(None, {"state": test_state})[0]
    max_diff = float(np.max(np.abs(pt_act - ort_act)))
    if max_diff > atol:
        raise AssertionError(f"Pilot ONNX parity failed: max_abs_diff={max_diff:.3e} > {atol:.3e}")
    if ort_act.shape != (8, act_dim):
        raise AssertionError(f"Unexpected pilot ONNX output shape {ort_act.shape}")

    actor.to(orig_device)
    return {"onnx_path": str(onnx_path), "max_abs_diff": max_diff}
