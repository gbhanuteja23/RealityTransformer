"""Scene & PathTracer Suite — Feature F6: Scene Graph & Transform (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import signal

from harness.e2e_api import E2ETestCase, TestContext, TestResult, TestStatus
from harness.process_runner import run_engine_cli


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_scene_cpp(ctx: TestContext, case_id: str, required_fixtures: tuple[str, ...] = ()) -> TestResult:
    exe = ctx.require_cpp_target("scene_contract_test")
    for rel in required_fixtures:
        ctx.require_file(rel, f"Required E2E fixture {rel}")
    res = run_engine_cli(exe, ["--case", case_id], cwd=ctx.repo_root, timeout_s=30.0)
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


def _run_f6_t1_01(ctx: TestContext) -> TestResult:
    return _run_scene_cpp(ctx, "F6_T1_01")


def _run_f6_t1_02(ctx: TestContext) -> TestResult:
    return _run_scene_cpp(ctx, "F6_T1_02")


def _run_f6_t1_03(ctx: TestContext) -> TestResult:
    return _run_scene_cpp(ctx, "F6_T1_03")


def _run_f6_t1_04(ctx: TestContext) -> TestResult:
    return _run_scene_cpp(ctx, "F6_T1_04")


def _run_f6_t1_05(ctx: TestContext) -> TestResult:
    return _run_scene_cpp(ctx, "F6_T1_05")


def _run_f6_t2_01(ctx: TestContext) -> TestResult:
    return _run_scene_cpp(ctx, "F6_T2_01")


def _run_f6_t2_02(ctx: TestContext) -> TestResult:
    return _run_scene_cpp(ctx, "F6_T2_02")


def _run_f6_t2_03(ctx: TestContext) -> TestResult:
    return _run_scene_cpp(ctx, "F6_T2_03")


def _run_f6_t2_04(ctx: TestContext) -> TestResult:
    return _run_scene_cpp(ctx, "F6_T2_04")


def _run_f6_t2_05(ctx: TestContext) -> TestResult:
    return _run_scene_cpp(ctx, "F6_T2_05", ("tests/e2e/fixtures/scenes/invalid_cycle.json",))


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F6_T1_01", "Transform TRS produces exact local/world and normal matrices", "F6", 1, "scene_pathtracer", "Verify Transform T*R*S world matrix and transpose-inverse normal matrix", _run_f6_t1_01),
        E2ETestCase("F6_T1_02", "3-level parent-child-grandchild hierarchy propagates world transforms", "F6", 1, "scene_pathtracer", "Verify Scene::SetEntityParent + UpdateTransforms 3-level multiplication", _run_f6_t1_02),
        E2ETestCase("F6_T1_03", "Transform dirty-flag caching skips clean updates and propagates parent edits", "F6", 1, "scene_pathtracer", "Verify UpdateTransforms return boolean and descendant dirty propagation", _run_f6_t1_03),
        E2ETestCase("F6_T1_04", "Transform::SetFromMatrix round-trips TRS and negative-scale mirror matrices", "F6", 1, "scene_pathtracer", "Verify SetFromMatrix decomposition for positive and negative determinant matrices", _run_f6_t1_04),
        E2ETestCase("F6_T1_05", "Entity creation, Translate/Rotate, reparenting and unparenting update state cleanly", "F6", 1, "scene_pathtracer", "Verify CreateEntity, children lists, unparenting, and geometryDirty flag", _run_f6_t1_05),
        E2ETestCase("F6_T2_01", "Self-parenting and cyclic hierarchies rejected without corrupting links", "F6", 2, "scene_pathtracer", "Verify SetEntityParent rejects self-parenting and 3-node cycles cleanly", _run_f6_t2_01),
        E2ETestCase("F6_T2_02", "Out-of-range entity and parent indices rejected safely", "F6", 2, "scene_pathtracer", "Verify out-of-range entity/parent indices return false without crash", _run_f6_t2_02),
        E2ETestCase("F6_T2_03", "Singular zero-scale transform falls back normal matrix without NaN/Inf", "F6", 2, "scene_pathtracer", "Verify zero-scale Transform produces finite world matrix and identity normal matrix", _run_f6_t2_03),
        E2ETestCase("F6_T2_04", "Zero quaternion SetRotation and Rotate normalize cleanly without NaN", "F6", 2, "scene_pathtracer", "Verify zero-length quaternion normalizes safely to identity", _run_f6_t2_04),
        E2ETestCase("F6_T2_05", "Scene::Clear resets state cleanly and invalid_cycle.json is rejected", "F6", 2, "scene_pathtracer", "Verify Scene::Clear resets vectors/IDs/flags and invalid_cycle.json fails cleanly", _run_f6_t2_05),
    ]
