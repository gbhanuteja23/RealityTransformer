"""Quaternion (x, y, z, w) <-> Continuous 6D Rotation (Zhou et al., CVPR 2019).

Eliminates quaternion double-cover discontinuities (q == -q) inside neural World Models
while preserving exact round-trip reconstruction back to canonical positive-hemisphere
unit quaternions (w >= 0) for SceneSnapshot ghost rendering.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


def canonicalize_quat_np(q: np.ndarray) -> np.ndarray:
    """Normalize (..., 4) xyzw quaternion and enforce w >= 0 hemisphere."""
    q = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    safe_norm = np.where(norm < 1e-8, 1.0, norm)
    qn = q / safe_norm
    sign = np.where(qn[..., 3:4] < 0.0, -1.0, 1.0).astype(np.float32)
    return qn * sign


def quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    """Convert (..., 4) xyzw quaternion to (..., 3, 3) rotation matrix."""
    qn = canonicalize_quat_np(q)
    x, y, z, w = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)

    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)

    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    row0 = np.stack([r00, r01, r02], axis=-1)
    row1 = np.stack([r10, r11, r12], axis=-1)
    row2 = np.stack([r20, r21, r22], axis=-1)
    return np.stack([row0, row1, row2], axis=-2).astype(np.float32)


def quat_to_rot6d_np(q: np.ndarray) -> np.ndarray:
    """Convert (..., 4) xyzw quaternion to (..., 6) continuous 6D rotation (first two columns)."""
    R = quat_to_rotmat_np(q)
    # Columns 0 and 1 concatenated: [c0_x, c0_y, c0_z, c1_x, c1_y, c1_z]
    c0 = R[..., :, 0]
    c1 = R[..., :, 1]
    return np.concatenate([c0, c1], axis=-1).astype(np.float32)


def rot6d_to_rotmat_np(r6: np.ndarray) -> np.ndarray:
    """Gram-Schmidt orthonormalize (..., 6) -> (..., 3, 3) proper rotation matrix."""
    r6 = np.asarray(r6, dtype=np.float32)
    a1 = r6[..., 0:3]
    a2 = r6[..., 3:6]

    b1_norm = np.linalg.norm(a1, axis=-1, keepdims=True)
    b1 = a1 / np.where(b1_norm < 1e-8, 1.0, b1_norm)

    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    u2 = a2 - proj
    b2_norm = np.linalg.norm(u2, axis=-1, keepdims=True)
    b2 = u2 / np.where(b2_norm < 1e-8, 1.0, b2_norm)

    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1).astype(np.float32)


def rotmat_to_quat_np(R: np.ndarray) -> np.ndarray:
    """Convert (..., 3, 3) rotation matrix to canonical (..., 4) xyzw quaternion (Shepperd method)."""
    R = np.asarray(R, dtype=np.float32)
    orig_shape = R.shape[:-2]
    Rm = R.reshape(-1, 3, 3)
    out = np.zeros((Rm.shape[0], 4), dtype=np.float32)

    for i in range(Rm.shape[0]):
        m = Rm[i]
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (m[2, 1] - m[1, 2]) / s
            y = (m[0, 2] - m[2, 0]) / s
            z = (m[1, 0] - m[0, 1]) / s
        elif (m[0, 0] > m[1, 1]) and (m[0, 0] > m[2, 2]):
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
        out[i] = [x, y, z, w]

    return canonicalize_quat_np(out.reshape(*orig_shape, 4))


def rot6d_to_quat_np(r6: np.ndarray) -> np.ndarray:
    """Convert (..., 6) continuous 6D rotation to canonical (..., 4) xyzw quaternion."""
    return rotmat_to_quat_np(rot6d_to_rotmat_np(r6))


def encode_rover_obs_np(raw_obs: np.ndarray) -> np.ndarray:
    """Convert RoverPusher3D raw obs (..., 30) -> continuous 6D-rotation obs (..., 34).

    Raw layout:
      [0:3]   rover_pos
      [3:7]   rover_quat (xyzw)  --> replaced by [3:9] rover_rot6d
      [7:13]  rover_lin_vel + rover_ang_vel --> [9:15]
      [13:16] block_pos --> [15:18]
      [16:20] block_quat (xyzw)  --> replaced by [18:24] block_rot6d
      [20:26] block_lin_vel + block_ang_vel --> [24:30]
      [26:30] goal_pos + dist --> [30:34]
    """
    raw_obs = np.asarray(raw_obs, dtype=np.float32)
    r6_rover = quat_to_rot6d_np(raw_obs[..., 3:7])
    r6_block = quat_to_rot6d_np(raw_obs[..., 16:20])
    return np.concatenate(
        [
            raw_obs[..., 0:3],
            r6_rover,
            raw_obs[..., 7:16],
            r6_block,
            raw_obs[..., 20:30],
        ],
        axis=-1,
    ).astype(np.float32)


def decode_rover_obs_np(enc_obs: np.ndarray) -> np.ndarray:
    """Convert encoded RoverPusher3D obs (..., 34) -> raw obs (..., 30) with canonical quats."""
    enc_obs = np.asarray(enc_obs, dtype=np.float32)
    q_rover = rot6d_to_quat_np(enc_obs[..., 3:9])
    q_block = rot6d_to_quat_np(enc_obs[..., 18:24])
    return np.concatenate(
        [
            enc_obs[..., 0:3],
            q_rover,
            enc_obs[..., 9:18],
            q_block,
            enc_obs[..., 24:34],
        ],
        axis=-1,
    ).astype(np.float32)


def encode_tejas_obs_np(raw_obs: np.ndarray) -> np.ndarray:
    """Convert HalTejasFlight3D raw obs (..., 26) -> continuous 6D-rotation obs (..., 28).

    Raw layout:
      [0:3]   jet_pos (x_m, y_agl_m, z_km)
      [3:7]   jet_quat (xyzw) --> replaced by [3:9] jet_rot6d
      [7:26]  vel, ang_vel, wind, aero telemetry, mission signals --> [9:28]
    """
    raw_obs = np.asarray(raw_obs, dtype=np.float32)
    r6_jet = quat_to_rot6d_np(raw_obs[..., 3:7])
    return np.concatenate(
        [
            raw_obs[..., 0:3],
            r6_jet,
            raw_obs[..., 7:26],
        ],
        axis=-1,
    ).astype(np.float32)


def decode_tejas_obs_np(enc_obs: np.ndarray) -> np.ndarray:
    """Convert encoded HalTejasFlight3D obs (..., 28) -> raw obs (..., 26) with canonical quat."""
    enc_obs = np.asarray(enc_obs, dtype=np.float32)
    q_jet = rot6d_to_quat_np(enc_obs[..., 3:9])
    return np.concatenate(
        [
            enc_obs[..., 0:3],
            q_jet,
            enc_obs[..., 9:28],
        ],
        axis=-1,
    ).astype(np.float32)


def orthonormalize_rot6d_torch(r6: "torch.Tensor") -> "torch.Tensor":
    """Differentiable Gram-Schmidt normalization on (..., 6) tensor for stable autoregressive rollouts."""
    a1 = r6[..., 0:3]
    a2 = r6[..., 3:6]
    b1 = a1 / torch.clamp(torch.linalg.norm(a1, dim=-1, keepdim=True), min=1e-6)
    u2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = u2 / torch.clamp(torch.linalg.norm(u2, dim=-1, keepdim=True), min=1e-6)
    return torch.cat([b1, b2], dim=-1)


def normalize_env_state_torch(state: "torch.Tensor", env_name: str) -> "torch.Tensor":
    """Project predicted neural state back onto valid SO(2)/SO(3) manifold during rollouts."""
    if env_name == "rover_pusher3d" and state.shape[-1] == 34:
        r_rot = orthonormalize_rot6d_torch(state[..., 3:9])
        b_rot = orthonormalize_rot6d_torch(state[..., 18:24])
        return torch.cat(
            [state[..., 0:3], r_rot, state[..., 9:18], b_rot, state[..., 24:34]],
            dim=-1,
        )
    if env_name in ("hal_tejas3d", "hal_tejas", "tejas") and state.shape[-1] == 28:
        j_rot = orthonormalize_rot6d_torch(state[..., 3:9])
        return torch.cat([state[..., 0:3], j_rot, state[..., 9:28]], dim=-1)
    if env_name == "cartpole3d" and state.shape[-1] == 10:
        sc = state[..., 5:7]
        sc_norm = sc / torch.clamp(torch.linalg.norm(sc, dim=-1, keepdim=True), min=1e-6)
        return torch.cat([state[..., 0:5], sc_norm, state[..., 7:10]], dim=-1)
    return state
