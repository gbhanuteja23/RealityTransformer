"""Zero-dependency Python State Bridge client for RealityTransformer Studio.

Streams external physics solver poses (MuJoCo, NVIDIA Isaac Sim / PhysX, PyTorch World Models)
onto an OpenUSD (.usda) stage loaded inside RealityTransformer Studio over UDP.
"""
from __future__ import annotations

import socket
import struct
from dataclasses import dataclass
from typing import Mapping, Sequence

STATE_BRIDGE_MAGIC = 0x52545342  # "RTSB"
STATE_BRIDGE_VERSION = 1
FLAG_SOURCE_Z_UP = 1 << 0
FLAG_QUAT_WXYZ = 1 << 1

DEFAULT_BRIDGE_HOST = "127.0.0.1"
DEFAULT_BRIDGE_PORT = 5555
MAX_UDP_DATAGRAM_BYTES = 65000

_HEADER_STRUCT = struct.Struct("<IHHQdII32s")
_PRIM_TAIL_STRUCT = struct.Struct("<3f4f3fB")
_GHOST_TAIL_STRUCT = struct.Struct("<3f4ff")


@dataclass
class PrimState:
    pos: Sequence[float]
    quat: Sequence[float] = (0.0, 0.0, 0.0, 1.0)
    scale: Sequence[float] = (1.0, 1.0, 1.0)
    visible: bool = True


@dataclass
class GhostState:
    pred_pos: Sequence[float]
    pred_quat: Sequence[float] = (0.0, 0.0, 0.0, 1.0)
    epistemic_std: float = 0.0


def encode_state_bridge_frame(
    step_index: int,
    sim_time_sec: float,
    prims: Mapping[str, PrimState | tuple],
    ghosts: Mapping[str, GhostState | tuple] | None = None,
    *,
    source_name: str = "ExternalPython",
    z_up: bool = False,
    quat_wxyz: bool = False,
) -> bytes:
    """Pack prim poses and optional ghost overlays into a single binary UDP datagram.

    Raises ValueError if the encoded payload exceeds MAX_UDP_DATAGRAM_BYTES (65,000 bytes).
    """
    flags = (FLAG_SOURCE_Z_UP if z_up else 0) | (FLAG_QUAT_WXYZ if quat_wxyz else 0)
    ghosts = ghosts or {}

    name_bytes = source_name.encode("utf-8")[:31].ljust(32, b"\x00")
    parts: list[bytes] = [
        _HEADER_STRUCT.pack(
            STATE_BRIDGE_MAGIC,
            STATE_BRIDGE_VERSION,
            flags,
            int(step_index),
            float(sim_time_sec),
            len(prims),
            len(ghosts),
            name_bytes,
        )
    ]
    total_bytes = _HEADER_STRUCT.size

    for path, val in prims.items():
        if isinstance(val, PrimState):
            pos, quat, scale, vis = val.pos, val.quat, val.scale, val.visible
        else:
            pos = val[0]
            quat = val[1] if len(val) > 1 else ((1.0, 0.0, 0.0, 0.0) if quat_wxyz else (0.0, 0.0, 0.0, 1.0))
            scale = val[2] if len(val) > 2 else (1.0, 1.0, 1.0)
            vis = bool(val[3]) if len(val) > 3 else True

        path_bytes = path.encode("utf-8")
        if len(path_bytes) > 65535:
            raise ValueError(f"USD prim path too long ({len(path_bytes)} bytes): {path[:64]}")
        chunk = (
            struct.pack("<H", len(path_bytes))
            + path_bytes
            + _PRIM_TAIL_STRUCT.pack(
                float(pos[0]), float(pos[1]), float(pos[2]),
                float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]),
                float(scale[0]), float(scale[1]), float(scale[2]),
                1 if vis else 0,
            )
        )
        total_bytes += len(chunk)
        if total_bytes > MAX_UDP_DATAGRAM_BYTES:
            raise ValueError(
                f"StateBridge UDP datagram exceeds {MAX_UDP_DATAGRAM_BYTES}-byte limit "
                f"({total_bytes} bytes). Reduce prim count or split updates across frames."
            )
        parts.append(chunk)

    for path, val in ghosts.items():
        if isinstance(val, GhostState):
            pos, quat, std = val.pred_pos, val.pred_quat, val.epistemic_std
        else:
            pos = val[0]
            quat = val[1] if len(val) > 1 else ((1.0, 0.0, 0.0, 0.0) if quat_wxyz else (0.0, 0.0, 0.0, 1.0))
            std = float(val[2]) if len(val) > 2 else 0.0

        path_bytes = path.encode("utf-8")
        if len(path_bytes) > 65535:
            raise ValueError(f"Ghost USD prim path too long ({len(path_bytes)} bytes): {path[:64]}")
        chunk = (
            struct.pack("<H", len(path_bytes))
            + path_bytes
            + _GHOST_TAIL_STRUCT.pack(
                float(pos[0]), float(pos[1]), float(pos[2]),
                float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]),
                float(std),
            )
        )
        total_bytes += len(chunk)
        if total_bytes > MAX_UDP_DATAGRAM_BYTES:
            raise ValueError(
                f"StateBridge UDP datagram exceeds {MAX_UDP_DATAGRAM_BYTES}-byte limit "
                f"({total_bytes} bytes). Reduce ghost count or split updates across frames."
            )
        parts.append(chunk)

    return b"".join(parts)


class StateBridgeClient:
    """Lightweight UDP state sender from external Python solvers into RealityTransformer Studio."""

    def __init__(
        self,
        host: str = DEFAULT_BRIDGE_HOST,
        port: int = DEFAULT_BRIDGE_PORT,
        *,
        source_name: str = "ExternalPython",
        z_up: bool = False,
        quat_wxyz: bool = False,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.source_name = source_name
        self.z_up = z_up
        self.quat_wxyz = quat_wxyz
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send_frame(
        self,
        step_index: int,
        sim_time_sec: float,
        prims: Mapping[str, PrimState | tuple],
        ghosts: Mapping[str, GhostState | tuple] | None = None,
    ) -> int:
        payload = encode_state_bridge_frame(
            step_index=step_index,
            sim_time_sec=sim_time_sec,
            prims=prims,
            ghosts=ghosts,
            source_name=self.source_name,
            z_up=self.z_up,
            quat_wxyz=self.quat_wxyz,
        )
        return self._sock.sendto(payload, (self.host, self.port))

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None  # type: ignore[assignment]

    def __enter__(self) -> "StateBridgeClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def build_mujoco_prim_states(
    body_to_usd_path: Mapping[int, str],
    xpos: Sequence[Sequence[float]],
    xquat_wxyz: Sequence[Sequence[float]],
    scales: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, PrimState]:
    """Map MuJoCo mjData.xpos / mjData.xquat (Z-up, wxyz) to USD prim pose states."""
    scales = scales or {}
    out: dict[str, PrimState] = {}
    for body_id, usd_path in body_to_usd_path.items():
        out[usd_path] = PrimState(
            pos=xpos[body_id],
            quat=xquat_wxyz[body_id],
            scale=scales.get(usd_path, (1.0, 1.0, 1.0)),
            visible=True,
        )
    return out


def build_isaac_prim_states(
    prim_paths: Sequence[str],
    positions_zup: Sequence[Sequence[float]],
    orientations_wxyz: Sequence[Sequence[float]],
    scales: Sequence[Sequence[float]] | None = None,
) -> dict[str, PrimState]:
    """Map Isaac Sim / PhysX tensor outputs (Z-up, wxyz) to USD prim pose states."""
    out: dict[str, PrimState] = {}
    for idx, usd_path in enumerate(prim_paths):
        out[usd_path] = PrimState(
            pos=positions_zup[idx],
            quat=orientations_wxyz[idx],
            scale=scales[idx] if scales is not None else (1.0, 1.0, 1.0),
            visible=True,
        )
    return out
