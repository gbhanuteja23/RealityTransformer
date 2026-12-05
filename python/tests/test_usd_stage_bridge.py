"""Tests for v1.0.1 OpenUSD (.usda) shared schema, FrameTransform, and C++/Python State Bridge."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from rt_wm import _rt_core
from rt_wm.usd import (
    MAX_UDP_DATAGRAM_BYTES,
    GhostState,
    PrimState,
    StateBridgeClient,
    build_mujoco_prim_states,
    encode_state_bridge_frame,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGES_DIR = REPO_ROOT / "cpp" / "rt_renderer" / "assets" / "stages"
ROVER_USDA = STAGES_DIR / "rover_arena.usda"
ZUP_USDA = STAGES_DIR / "zup_robotics_test.usda"


def test_rt_core_usda_load_and_roundtrip(tmp_path: Path) -> None:
    for stage_path, expected_axis in [(ROVER_USDA, _rt_core.UpAxis.Y), (ZUP_USDA, _rt_core.UpAxis.Z)]:
        assert stage_path.exists(), f"Missing sample stage: {stage_path}"
        stage = _rt_core.load_usda(str(stage_path))
        assert stage.up_axis == expected_axis
        assert len(stage.prims) >= 5
        assert len(stage.materials) >= 4
        assert len(stage.warnings) == 0

        out_path = tmp_path / f"roundtrip_{stage_path.name}"
        _rt_core.save_usda(stage, str(out_path))
        reparsed = _rt_core.load_usda(str(out_path))
        assert reparsed.up_axis == stage.up_axis
        assert len(reparsed.materials) == len(stage.materials)

    # Verify spec-compliant PhysicsMaterialAPI resolution via material:binding:physics
    rover_stage = _rt_core.load_usda(str(ROVER_USDA))
    rover = rover_stage.find_prim("/World/Rover")
    assert rover is not None
    assert rover.physics.has_rigid_body
    assert rover.physics.physics_material_binding == "/World/Materials/RoverBody"
    pm = rover_stage.resolve_physics_material(rover)
    assert pm.has_physics_material
    assert math.isclose(pm.static_friction, 0.78, abs_tol=1e-4)
    assert math.isclose(pm.dynamic_friction, 0.65, abs_tol=1e-4)
    assert math.isclose(pm.restitution, 0.06, abs_tol=1e-4)


def test_frame_transform_scale_permutation_and_conjugation() -> None:
    s_z = [1.5, 0.4, 2.7]
    s_y = _rt_core.FrameTransform.scale_z_to_y(s_z, 1.0)
    assert np.allclose(s_y, [1.5, 2.7, 0.4], atol=1e-5)

    p_z = [1.2, -2.5, 0.9]
    p_y = _rt_core.FrameTransform.pos_z_to_y(p_z, 1.0)
    assert np.allclose(p_y, [1.2, 0.9, 2.5], atol=1e-5)
    assert np.allclose(_rt_core.FrameTransform.pos_y_to_z(p_y, 1.0), p_z, atol=1e-5)

    # 90 deg yaw around +Z in Z-up should become 90 deg yaw around +Y in Y-up via conjugation
    q_z_xyzw = [0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)]
    q_y_xyzw = _rt_core.FrameTransform.quat_z_to_y(q_z_xyzw)
    assert np.allclose(q_y_xyzw, [0.0, math.sin(math.pi / 4.0), 0.0, math.cos(math.pi / 4.0)], atol=1e-5)


def test_python_udp_bridge_client_to_cpp_server_and_size_guard() -> None:
    # 1. Datagram > 65,000 bytes must fail loudly
    huge_prims = {
        f"/World/OversizedGroup/SubNode/PrimNumber_{i:04d}": PrimState(pos=(0.0, 0.0, 0.0))
        for i in range(1500)
    }
    with pytest.raises(ValueError, match=str(MAX_UDP_DATAGRAM_BYTES)):
        encode_state_bridge_frame(0, 0.0, huge_prims)

    # 2. Live Python StateBridgeClient (Z-up, wxyz) -> C++ StateBridgeServer loopback round-trip
    port = 15559
    server = _rt_core.StateBridgeServer()
    server.start("127.0.0.1", port)
    try:
        q_wxyz = (math.cos(math.pi / 6.0), 0.0, 0.0, math.sin(math.pi / 6.0))
        mujoco_states = build_mujoco_prim_states(
            body_to_usd_path={0: "/World/TargetCube"},
            xpos=[(1.0, 2.0, 3.0)],
            xquat_wxyz=[q_wxyz],
            scales={"/World/TargetCube": (0.4, 0.25, 0.55)},
        )
        with StateBridgeClient("127.0.0.1", port, source_name="MuJoCoPyTest", z_up=True, quat_wxyz=True) as client:
            sent = client.send_frame(
                step_index=77,
                sim_time_sec=1.25,
                prims=mujoco_states,
                ghosts={"/World/TargetCube": GhostState(pred_pos=(1.1, 2.0, 3.0), pred_quat=q_wxyz, epistemic_std=0.33)},
            )
            assert sent > 64

        frame = None
        for _ in range(40):
            frame = server.poll_latest()
            if frame is not None:
                break
            time.sleep(0.005)

        assert frame is not None, "C++ StateBridgeServer did not receive Python UDP packet"
        assert frame.step_index == 77
        assert frame.source_name == "MuJoCoPyTest"
        assert len(frame.prims) == 1
        assert len(frame.ghosts) == 1
        assert np.allclose(frame.prims[0].pos, [1.0, 3.0, -2.0], atol=1e-4)
        assert np.allclose(frame.prims[0].scale, [0.4, 0.55, 0.25], atol=1e-4)
        assert math.isclose(frame.ghosts[0].epistemic_std, 0.33, abs_tol=1e-4)
    finally:
        server.stop()


def test_pxr_official_openusd_schema_compliance(tmp_path: Path) -> None:
    """Guardrail 5: Optional validation against Pixar's official OpenUSD Python runtime (`usd-core`)."""
    pxr = pytest.importorskip("pxr")
    Usd = pxr.Usd
    UsdGeom = pxr.UsdGeom
    UsdShade = pxr.UsdShade
    UsdPhysics = pxr.UsdPhysics

    # Also test a freshly C++-serialized round-trip export alongside both sample stages
    rt_stage = _rt_core.load_usda(str(ROVER_USDA))
    exported_path = tmp_path / "exported_rover_arena.usda"
    _rt_core.save_usda(rt_stage, str(exported_path))

    for usda_file, expected_axis in [
        (ROVER_USDA, UsdGeom.Tokens.y),
        (ZUP_USDA, UsdGeom.Tokens.z),
        (exported_path, UsdGeom.Tokens.y),
    ]:
        stage = Usd.Stage.Open(str(usda_file))
        assert stage is not None, f"pxr failed to open {usda_file}"
        assert UsdGeom.GetStageUpAxis(stage) == expected_axis

        # Validate UsdShade materials have connected UsdPreviewSurface + PhysicsMaterialAPI
        materials_found = 0
        phys_materials_found = 0
        for prim in stage.Traverse():
            if prim.IsA(UsdShade.Material):
                materials_found += 1
                mat = UsdShade.Material(prim)
                surface_output = mat.GetSurfaceOutput()
                assert surface_output.HasConnectedSource(), f"Material {prim.GetPath()} missing surface connection"
                if prim.HasAPI(UsdPhysics.MaterialAPI):
                    phys_materials_found += 1
                    pmat = UsdPhysics.MaterialAPI(prim)
                    assert pmat.GetStaticFrictionAttr().HasAuthoredValue()
                    assert pmat.GetRestitutionAttr().HasAuthoredValue()
        assert materials_found >= 4
        assert phys_materials_found >= 3
