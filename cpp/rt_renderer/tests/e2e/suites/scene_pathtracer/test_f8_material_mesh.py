"""Scene & PathTracer Suite — Feature F8: PBR Material & Mesh Representation (5 Tier 1 + 5 Tier 2)."""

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


def _run_mat_mesh_case(ctx: TestContext, case_id: str, needs_gl: bool = False) -> TestResult:
    exe = ctx.require_cpp_target("scene_contract_test")
    if needs_gl:
        res = run_engine_xvfb(exe, ["--case", case_id], cwd=ctx.repo_root, timeout_s=30.0, gl_backend=ctx.gl_backend)
    else:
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


def _run_f8_t1_01(ctx: TestContext) -> TestResult:
    return _run_mat_mesh_case(ctx, "F8_T1_01", needs_gl=False)


def _run_f8_t1_02(ctx: TestContext) -> TestResult:
    return _run_mat_mesh_case(ctx, "F8_T1_02", needs_gl=False)


def _run_f8_t1_03(ctx: TestContext) -> TestResult:
    return _run_mat_mesh_case(ctx, "F8_T1_03", needs_gl=False)


def _run_f8_t1_04(ctx: TestContext) -> TestResult:
    return _run_mat_mesh_case(ctx, "F8_T1_04", needs_gl=True)


def _run_f8_t1_05(ctx: TestContext) -> TestResult:
    return _run_mat_mesh_case(ctx, "F8_T1_05", needs_gl=True)


def _run_f8_t2_01(ctx: TestContext) -> TestResult:
    return _run_mat_mesh_case(ctx, "F8_T2_01", needs_gl=True)


def _run_f8_t2_02(ctx: TestContext) -> TestResult:
    return _run_mat_mesh_case(ctx, "F8_T2_02", needs_gl=False)


def _run_f8_t2_03(ctx: TestContext) -> TestResult:
    return _run_mat_mesh_case(ctx, "F8_T2_03", needs_gl=False)


def _run_f8_t2_04(ctx: TestContext) -> TestResult:
    return _run_mat_mesh_case(ctx, "F8_T2_04", needs_gl=True)


def _run_f8_t2_05(ctx: TestContext) -> TestResult:
    return _run_mat_mesh_case(ctx, "F8_T2_05", needs_gl=False)


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F8_T1_01", "Material PBR properties and IsEmissive contract", "F8", 1, "scene_pathtracer", "Verify Material fields and IsEmissive positive strength+color logic", _run_f8_t1_01),
        E2ETestCase("F8_T1_02", "Vertex 32B layout and Mesh::CreateUVSphere geometry/bounds", "F8", 1, "scene_pathtracer", "Verify sizeof(Vertex)==32 and valid finite UVSphere vertices/normals/bounds", _run_f8_t1_02),
        E2ETestCase("F8_T1_03", "Mesh::ComputeBounds produces tight AABB min/max/Center/Extent", "F8", 1, "scene_pathtracer", "Verify exact AABB enclosure, Center(), and Extent()", _run_f8_t1_03),
        E2ETestCase("F8_T1_04", "Mesh GPU upload, dirty re-upload, and ReleaseGPU preserve clean GL state", "F8", 1, "scene_pathtracer", "Verify UploadToGPU, EnsureGPUUploaded, ReleaseGPU, and VerifyCleanGLState", _run_f8_t1_04),
        E2ETestCase("F8_T1_05", "Mesh copy semantics deep-copy CPU buffers without double-freeing GPU handles", "F8", 1, "scene_pathtracer", "Verify Mesh copy ctor/assignment resets GPU dirty state safely", _run_f8_t1_05),
        E2ETestCase("F8_T2_01", "Empty Mesh returns invalid AABB, 0 triangles, and false UploadToGPU cleanly", "F8", 2, "scene_pathtracer", "Verify empty Mesh handling with active GL 4.6 context", _run_f8_t2_01),
        E2ETestCase("F8_T2_02", "Degenerate CreateUVSphere inputs (radius<=0, stacks=0, slices=0) clamp safely", "F8", 2, "scene_pathtracer", "Verify zero/negative sphere parameters avoid NaN and segfault", _run_f8_t2_02),
        E2ETestCase("F8_T2_03", "Boundary/invalid Material values and NaN JSON rejection behave safely", "F8", 2, "scene_pathtracer", "Verify 0/negative emissionStrength and NaN material JSON handling", _run_f8_t2_03),
        E2ETestCase("F8_T2_04", "Unaligned index count and OOB index do not crash GetTriangleCount or UploadToGPU", "F8", 2, "scene_pathtracer", "Verify truncated index list safety on CPU and GPU upload", _run_f8_t2_04),
        E2ETestCase("F8_T2_05", "Invalid AABB Expand is a no-op and Center/Extent return finite zero", "F8", 2, "scene_pathtracer", "Verify AABB invalid state invariants and Reset()", _run_f8_t2_05),
    ]
