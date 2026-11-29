"""Scene & PathTracer Suite — Feature F12: CPU SAH-Binned Binary BVH Builder (5 Tier 1 + 5 Tier 2)."""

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


def _run_bvh_cpp(
    ctx: TestContext,
    case_id: str,
    require_assets: bool = False,
    required_fixtures: tuple[str, ...] = (),
) -> TestResult:
    exe = ctx.require_cpp_target("pathtracer_contract_test")
    if require_assets:
        ctx.require_dir("assets/models", "PBR Showcase models directory")
    for rel in required_fixtures:
        ctx.require_file(rel, f"Required E2E fixture {rel}")
    res = run_engine_cli(exe, ["--case", case_id], cwd=ctx.repo_root, timeout_s=45.0)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out after 45s")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-400:]}",
        )
    return TestResult(TestStatus.PASS, f"{case_id} passed via pathtracer_contract_test")


def _run_f12_t1_01(ctx: TestContext) -> TestResult:
    return _run_bvh_cpp(ctx, "F12_T1_01")


def _run_f12_t1_02(ctx: TestContext) -> TestResult:
    return _run_bvh_cpp(ctx, "F12_T1_02", require_assets=True)


def _run_f12_t1_03(ctx: TestContext) -> TestResult:
    return _run_bvh_cpp(ctx, "F12_T1_03")


def _run_f12_t1_04(ctx: TestContext) -> TestResult:
    return _run_bvh_cpp(ctx, "F12_T1_04")


def _run_f12_t1_05(ctx: TestContext) -> TestResult:
    return _run_bvh_cpp(ctx, "F12_T1_05", require_assets=True)


def _run_f12_t2_01(ctx: TestContext) -> TestResult:
    return _run_bvh_cpp(ctx, "F12_T2_01")


def _run_f12_t2_02(ctx: TestContext) -> TestResult:
    return _run_bvh_cpp(ctx, "F12_T2_02", required_fixtures=("tests/e2e/fixtures/obj/degenerate_collinear.obj",))


def _run_f12_t2_03(ctx: TestContext) -> TestResult:
    return _run_bvh_cpp(ctx, "F12_T2_03")


def _run_f12_t2_04(ctx: TestContext) -> TestResult:
    return _run_bvh_cpp(ctx, "F12_T2_04")


def _run_f12_t2_05(ctx: TestContext) -> TestResult:
    return _run_bvh_cpp(ctx, "F12_T2_05")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F12_T1_01", "BVHBuilder builds valid binary BVH and area lights for Cornell Box", "F12", 1, "scene_pathtracer", "Verify Cornell Box triangle/node/depth/light counts and zero skipped primitives", _run_f12_t1_01),
        E2ETestCase("F12_T1_02", "Strict AABB enclosure and exact single-visit triangle coverage invariant", "F12", 1, "scene_pathtracer", "Verify root/internal/leaf AABB enclosure across Cornell & PBR Showcase", _run_f12_t1_02),
        E2ETestCase("F12_T1_03", "World-space transform flattening and negative-scale winding flip", "F12", 1, "scene_pathtracer", "Verify hierarchical world triangle transforms and negative-det winding flip", _run_f12_t1_03),
        E2ETestCase("F12_T1_04", "Emissive light extraction (area, selectionPdf sum==1, triangle lightID)", "F12", 1, "scene_pathtracer", "Verify LightGPU extraction and TriangleGPU::meta.z consistency", _run_f12_t1_04),
        E2ETestCase("F12_T1_05", "PBR Showcase SAH BVH build stats (>1000 tris, non-trivial depth <=64)", "F12", 1, "scene_pathtracer", "Verify PBR Showcase SAH binning nodeCount and depth bounds", _run_f12_t1_05),
        E2ETestCase("F12_T2_01", "Empty scene builds cleanly with zero triangles/nodes/depth/lights", "F12", 2, "scene_pathtracer", "Verify empty scene BVHBuildResult returns zero counts safely", _run_f12_t2_01),
        E2ETestCase("F12_T2_02", "Degenerate and collinear triangles skipped cleanly while valid tris indexed", "F12", 2, "scene_pathtracer", "Verify degenerate_collinear.obj skips 4 degenerates and keeps 2 valid tris", _run_f12_t2_02),
        E2ETestCase("F12_T2_03", "Invisible, out-of-range, and singular zero-scale entities skipped safely", "F12", 2, "scene_pathtracer", "Verify invalid/invisible entity filtering without NaN AABBs", _run_f12_t2_03),
        E2ETestCase("F12_T2_04", "Coincident-centroid stress test (16 overlapping tris) terminates cleanly", "F12", 2, "scene_pathtracer", "Verify coincident centroids avoid infinite recursion or NaN splits", _run_f12_t2_04),
        E2ETestCase("F12_T2_05", "Extreme BVHBuildSettings (sahBins=1/128, maxDepth=4) clamp and bound depth", "F12", 2, "scene_pathtracer", "Verify sahBins clamping and maxDepth enforcement with full tri coverage", _run_f12_t2_05),
    ]
