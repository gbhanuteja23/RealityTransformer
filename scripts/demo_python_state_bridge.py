#!/usr/bin/env python3
"""Live Python -> RealityTransformer Studio State Bridge demo.

Streams 60 Hz Z-up (wxyz quaternion) poses + uncertainty-tinted World-Model Ghost overlays
into RealityTransformer Studio while `zup_robotics_test.usda` is loaded.

Usage:
    # Terminal 1: Launch Studio with the Z-up robotics stage & State Bridge enabled
    ./run.ps1 studio-stage

    # Terminal 2: Stream live external Z-up poses from Python into Studio
    python3 scripts/demo_python_state_bridge.py --host 127.0.0.1 --port 5555
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from rt_wm.usd import GhostState, PrimState, StateBridgeClient  # noqa: E402


def quat_axis_angle_wxyz(ax: float, ay: float, az: float, rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * rad
    s = math.sin(half)
    c = math.cos(half)
    norm = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
    return (c, ax / norm * s, ay / norm * s, az / norm * s)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stream live Z-up poses into RealityTransformer Studio.")
    parser.add_argument("--host", default="127.0.0.1", help="Target Studio State Bridge host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5555, help="Target Studio State Bridge UDP port (default: 5555)")
    parser.add_argument("--hz", type=float, default=60.0, help="Streaming rate in Hz (default: 60)")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional duration in seconds (0 = infinite)")
    parser.add_argument("--source", default="MuJoCo-Sim", help="Source solver label shown in Studio")
    args = parser.parse_args()

    dt = 1.0 / max(args.hz, 1.0)
    print(f"[StateBridge Demo] Streaming Z-up (wxyz) poses -> {args.host}:{args.port} at {args.hz:.0f} Hz (Ctrl+C to stop)")

    step = 0
    t0 = time.perf_counter()
    with StateBridgeClient(
        host=args.host,
        port=args.port,
        source_name=args.source,
        z_up=True,
        quat_wxyz=True,
    ) as client:
        try:
            while True:
                t = time.perf_counter() - t0
                if args.duration > 0.0 and t >= args.duration:
                    break

                # Smooth Z-up robotic arm pivot yaw + orbiting dynamic target cube & bouncing sphere
                pivot_q = quat_axis_angle_wxyz(0.0, 0.0, 1.0, 0.75 * math.sin(t * 1.1))
                cube_angle = t * 0.8
                cube_x = 1.35 + 0.45 * math.cos(cube_angle)
                cube_y = -0.55 + 0.45 * math.sin(cube_angle)
                cube_z = 0.45 + 0.12 * abs(math.sin(t * 2.2))
                cube_q = quat_axis_angle_wxyz(0.25, 0.35, 1.0, t * 1.2)

                sphere_x = -1.25 + 0.35 * math.sin(t * 1.5)
                sphere_y = 0.85 + 0.35 * math.cos(t * 1.5)
                sphere_z = 0.34 + 0.25 * abs(math.sin(t * 2.6))

                # Synthetic World-Model Ghost with smoothly oscillating epistemic uncertainty (cyan -> amber -> magenta)
                epistemic = 0.04 + 0.36 * (0.5 + 0.5 * math.sin(t * 1.7))
                ghost_q = quat_axis_angle_wxyz(0.25, 0.35, 1.0, (t + 0.12) * 1.2)

                prims = {
                    "/World/ArmPivot": PrimState(pos=(0.0, 0.0, 0.55), quat=pivot_q, scale=(1.0, 1.0, 1.0)),
                    "/World/TargetCube": PrimState(pos=(cube_x, cube_y, cube_z), quat=cube_q, scale=(0.40, 0.25, 0.45)),
                    "/World/TargetSphere": PrimState(pos=(sphere_x, sphere_y, sphere_z), quat=(1.0, 0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)),
                }
                ghosts = {
                    "/World/TargetCube": GhostState(
                        pred_pos=(cube_x + 0.14 * math.sin(t * 2.0), cube_y + 0.10, cube_z + 0.05),
                        pred_quat=ghost_q,
                        epistemic_std=epistemic,
                    )
                }

                client.send_frame(step_index=step, sim_time_sec=t, prims=prims, ghosts=ghosts)
                step += 1
                time.sleep(dt)
        except KeyboardInterrupt:
            print(f"\n[StateBridge Demo] Stopped cleanly after {step} frames.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
