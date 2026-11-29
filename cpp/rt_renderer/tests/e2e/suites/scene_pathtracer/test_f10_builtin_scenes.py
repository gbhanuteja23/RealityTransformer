"""Scene & PathTracer Suite — Feature F10: Built-in Showcase Scenes (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import signal

from harness.e2e_api import E2ETestCase, PendingTargetError, TestContext, TestResult, TestStatus
from harness.process_runner import run_engine_cli, run_engine_xvfb


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_builtin_cpp(ctx: TestContext, case_id: str, require_assets: bool = False) -> TestResult:
    exe = ctx.require_cpp_target("scene_contract_test")
    if require_assets:
        ctx.require_dir("assets/models", "PBR Showcase models directory")
    out_dir = ctx.make_temp_dir(f"{case_id.lower()}_")
    res = run_engine_cli(exe, ["--case", case_id, "--out-dir", str(out_dir)], cwd=ctx.repo_root, timeout_s=45.0)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-400:]}",
        )
    return TestResult(TestStatus.PASS, f"{case_id} passed via scene_contract_test")


def _run_f10_t1_01(ctx: TestContext) -> TestResult:
    return _run_builtin_cpp(ctx, "F10_T1_01")


def _run_f10_t1_02(ctx: TestContext) -> TestResult:
    return _run_builtin_cpp(ctx, "F10_T1_02")


def _run_f10_t1_03(ctx: TestContext) -> TestResult:
    return _run_builtin_cpp(ctx, "F10_T1_03", require_assets=True)


def _run_f10_t1_04(ctx: TestContext) -> TestResult:
    models_dir = ctx.require_dir("assets/models", "Repository assets/models/ directory")
    expected_stems = (
        "showcase_pedestal",
        "showcase_torus",
        "showcase_chalice",
        "showcase_gear",
        "showcase_lights",
    )
    for stem in expected_stems:
        obj_path = models_dir / f"{stem}.obj"
        mtl_path = models_dir / f"{stem}.mtl"
        if not obj_path.is_file():
            return TestResult(TestStatus.FAIL, f"Missing PBR Showcase OBJ asset: {obj_path}")
        if not mtl_path.is_file():
            return TestResult(TestStatus.FAIL, f"Missing PBR Showcase MTL asset: {mtl_path}")

        obj_text = obj_path.read_text(encoding="utf-8", errors="replace")
        mtl_text = mtl_path.read_text(encoding="utf-8", errors="replace")
        if "\nv " not in ("\n" + obj_text) or "\nf " not in ("\n" + obj_text):
            return TestResult(TestStatus.FAIL, f"OBJ asset {obj_path.name} missing vertex/face records")
        if "newmtl " not in mtl_text:
            return TestResult(TestStatus.FAIL, f"MTL asset {mtl_path.name} missing newmtl definition")

    return TestResult(TestStatus.PASS, "All 5 PBR Showcase .obj/.mtl asset pairs validated under assets/models/")


def _run_f10_t1_05(ctx: TestContext) -> TestResult:
    return _run_builtin_cpp(ctx, "F10_T1_05", require_assets=True)


def _run_f10_t2_01(ctx: TestContext) -> TestResult:
    return _run_builtin_cpp(ctx, "F10_T2_01")


def _run_f10_t2_02(ctx: TestContext) -> TestResult:
    return _run_builtin_cpp(ctx, "F10_T2_02", require_assets=True)


def _run_f10_t2_03(ctx: TestContext) -> TestResult:
    return _run_builtin_cpp(ctx, "F10_T2_03", require_assets=True)


def _run_f10_t2_04(ctx: TestContext) -> TestResult:
    return _run_builtin_cpp(ctx, "F10_T2_04")


def _run_f10_t2_05(ctx: TestContext) -> TestResult:
    binary = ctx.require_binary()
    res = run_engine_xvfb(
        binary,
        ["--headless", "--frames", "1", "--scene", "__invalid_scene_999__"],
        cwd=ctx.repo_root,
        timeout_s=20.0,
        gl_backend=ctx.gl_backend,
    )
    if res.timed_out:
        return TestResult(TestStatus.FAIL, "CLI --scene check timed out")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"CLI --scene check crashed with signal {res.terminated_by_signal}")

    combined = res.stdout + "\n" + res.stderr
    if "deferred to M2-M5" in combined or "deferred to M2/M5" in combined:
        raise PendingTargetError(
            "RealityTransformer CLI --scene handling is still an M1-M4 stub (deferred to M2-M5)"
        )
    if res.returncode == 0:
        return TestResult(TestStatus.FAIL, "Invalid --scene '__invalid_scene_999__' unexpectedly exited 0")
    if not combined.strip():
        return TestResult(TestStatus.FAIL, "Invalid --scene exited non-zero without error message")
    return TestResult(TestStatus.PASS, f"Invalid --scene rejected cleanly by CLI (rc={res.returncode})")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F10_T1_01", "BuiltinScenes::LoadCornellBox creates walls, ceiling light, and 3 spheres", "F10", 1, "scene_pathtracer", "Verify Cornell Box entity hierarchy, transforms, and dirty flags", _run_f10_t1_01),
        E2ETestCase("F10_T1_02", "Cornell Box material contract (mirror, glass IOR 1.5, rough dielectric, light)", "F10", 1, "scene_pathtracer", "Verify Cornell Box PBR materials and SolidColor environment", _run_f10_t1_02),
        E2ETestCase("F10_T1_03", "BuiltinScenes::LoadPBRShowcase loads 5 OBJ/MTL assets, area lights & sky", "F10", 1, "scene_pathtracer", "Verify PBR Showcase geometry, emissive lights, and ProceduralSky", _run_f10_t1_03),
        E2ETestCase("F10_T1_04", "Repository assets/models/ contains all 5 valid PBR Showcase .obj/.mtl pairs", "F10", 1, "scene_pathtracer", "Verify showcase_pedestal/torus/chalice/gear/lights OBJ+MTL assets exist", _run_f10_t1_04),
        E2ETestCase("F10_T1_05", "Both showcase scenes have finite camera/bounds and pass SceneSerializer round-trip", "F10", 1, "scene_pathtracer", "Verify Cornell & PBR Showcase serialization round-trip equivalence", _run_f10_t1_05),
        E2ETestCase("F10_T2_01", "LoadPBRShowcase with nonexistent assetsRoot returns false preserving scene", "F10", 2, "scene_pathtracer", "Verify missing assetsRoot fails cleanly without mutating caller scene", _run_f10_t2_01),
        E2ETestCase("F10_T2_02", "LoadPBRShowcase with partial/corrupt models dir fails without partial mutation", "F10", 2, "scene_pathtracer", "Verify missing showcase_lights.obj and corrupt OBJ fail transactionally", _run_f10_t2_02),
        E2ETestCase("F10_T2_03", "Repeated switching between CornellBox and PBRShowcase leaks zero stale entities", "F10", 2, "scene_pathtracer", "Verify repeated showcase switching cleanly replaces scene contents", _run_f10_t2_03),
        E2ETestCase("F10_T2_04", "Loading showcase into dirty pre-populated scene clears prior state cleanly", "F10", 2, "scene_pathtracer", "Verify showcase load resets prior entities/materials and camera matrices", _run_f10_t2_04),
        E2ETestCase("F10_T2_05", "CLI invalid --scene name exits non-zero cleanly (PENDING_TARGET until M5)", "F10", 2, "scene_pathtracer", "Verify RealityTransformer --scene __invalid_scene_999__ rejects unknown scenes", _run_f10_t2_05),
    ]
