"""Scene & PathTracer Suite — Feature F9: Model Loaders & JSON Serializer (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import signal

from harness.e2e_api import E2ETestCase, TestContext, TestResult, TestStatus
from harness.process_runner import run_engine_cli, run_engine_xvfb


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_loader_case(
    ctx: TestContext,
    case_id: str,
    required_fixtures: tuple[str, ...] = (),
    needs_gl: bool = False,
) -> TestResult:
    exe = ctx.require_cpp_target("scene_contract_test")
    for rel in required_fixtures:
        ctx.require_file(rel, f"Required E2E fixture {rel}")
    out_dir = ctx.make_temp_dir(f"{case_id.lower()}_")
    args = ["--case", case_id, "--out-dir", str(out_dir)]
    if needs_gl:
        res = run_engine_xvfb(exe, args, cwd=ctx.repo_root, timeout_s=30.0, gl_backend=ctx.gl_backend)
    else:
        res = run_engine_cli(exe, args, cwd=ctx.repo_root, timeout_s=30.0)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out after 30s")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-400:]}",
        )
    return TestResult(TestStatus.PASS, f"{case_id} passed via scene_contract_test")


def _run_f9_t1_01(ctx: TestContext) -> TestResult:
    return _run_loader_case(
        ctx,
        "F9_T1_01",
        ("tests/e2e/fixtures/obj/valid_cube.obj", "tests/e2e/fixtures/obj/valid_cube.mtl"),
    )


def _run_f9_t1_02(ctx: TestContext) -> TestResult:
    return _run_loader_case(ctx, "F9_T1_02", ("tests/e2e/fixtures/gltf/valid_triangle.gltf",))


def _run_f9_t1_03(ctx: TestContext) -> TestResult:
    return _run_loader_case(ctx, "F9_T1_03")


def _run_f9_t1_04(ctx: TestContext) -> TestResult:
    return _run_loader_case(
        ctx,
        "F9_T1_04",
        ("tests/e2e/fixtures/scenes/valid_scene.json", "tests/e2e/fixtures/obj/valid_cube.obj"),
    )


def _run_f9_t1_05(ctx: TestContext) -> TestResult:
    return _run_loader_case(
        ctx,
        "F9_T1_05",
        ("tests/e2e/fixtures/textures/checker_4x4.png",),
        needs_gl=True,
    )


def _run_f9_t2_01(ctx: TestContext) -> TestResult:
    return _run_loader_case(ctx, "F9_T2_01")


def _run_f9_t2_02(ctx: TestContext) -> TestResult:
    return _run_loader_case(ctx, "F9_T2_02", ("tests/e2e/fixtures/obj/missing_mtl_ref.obj",))


def _run_f9_t2_03(ctx: TestContext) -> TestResult:
    return _run_loader_case(
        ctx,
        "F9_T2_03",
        ("tests/e2e/fixtures/obj/corrupt_malformed.obj", "tests/e2e/fixtures/gltf/corrupt_invalid.gltf"),
    )


def _run_f9_t2_04(ctx: TestContext) -> TestResult:
    return _run_loader_case(
        ctx,
        "F9_T2_04",
        (
            "tests/e2e/fixtures/scenes/corrupt_syntax.json",
            "tests/e2e/fixtures/scenes/invalid_cycle.json",
            "tests/e2e/fixtures/scenes/invalid_oob_indices.json",
        ),
    )


def _run_f9_t2_05(ctx: TestContext) -> TestResult:
    return _run_loader_case(ctx, "F9_T2_05", needs_gl=True)


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F9_T1_01", "ModelLoader::LoadObj loads valid_cube.obj/.mtl with 12 tris, 2 mats & transform", "F9", 1, "scene_pathtracer", "Verify OBJ+MTL loading, material properties, and ModelLoadOptions transform", _run_f9_t1_01),
        E2ETestCase("F9_T1_02", "ModelLoader::LoadGltf/LoadModel loads valid_triangle.gltf with PBR & TRS", "F9", 1, "scene_pathtracer", "Verify glTF 2.0 embedded base64 loading, PBR fields, and node TRS", _run_f9_t1_02),
        E2ETestCase("F9_T1_03", "SceneSerializer SaveToFile/LoadFromFile round-trips full scene hierarchy", "F9", 1, "scene_pathtracer", "Verify camera, environment, materials, meshes, and entity hierarchy round-trip", _run_f9_t1_03),
        E2ETestCase("F9_T1_04", "SceneSerializer loads valid_scene.json resolving relative OBJ & ProceduralSphere", "F9", 1, "scene_pathtracer", "Verify portable relative path resolution and parent-child world transforms", _run_f9_t1_04),
        E2ETestCase("F9_T1_05", "LoadTextureSafe loads checker_4x4.png under GL 4.6 and SerializeToString works", "F9", 1, "scene_pathtracer", "Verify Texture2D loading with clean GL state and string round-trip", _run_f9_t1_05),
        E2ETestCase("F9_T2_01", "Missing model files and unsupported extensions (.xyz/.glb) fail cleanly", "F9", 2, "scene_pathtracer", "Verify missing/unsupported models return false without mutating Scene", _run_f9_t2_01),
        E2ETestCase("F9_T2_02", "LoadObj recovers gracefully on missing_mtl_ref.obj with fallback material", "F9", 2, "scene_pathtracer", "Verify missing .mtl library falls back cleanly without crash", _run_f9_t2_02),
        E2ETestCase("F9_T2_03", "Corrupt/malformed OBJ and invalid glTF fail cleanly without segfault/OOB", "F9", 2, "scene_pathtracer", "Verify corrupt_malformed.obj and corrupt_invalid.gltf return failure", _run_f9_t2_03),
        E2ETestCase("F9_T2_04", "SceneSerializer rejects corrupt JSON, cycles, and OOB indices transactionally", "F9", 2, "scene_pathtracer", "Verify failed JSON loads leave pre-populated Scene untouched", _run_f9_t2_04),
        E2ETestCase("F9_T2_05", "Missing JSON, unwritable SaveToFile path, and missing PNG fail cleanly", "F9", 2, "scene_pathtracer", "Verify IO failure paths and LoadTextureSafe nullopt on missing file", _run_f9_t2_05),
    ]
