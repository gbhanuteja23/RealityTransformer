"""Foundation Suite — Feature F5: RHI Abstractions & Shader Logging (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import signal

from harness.e2e_api import E2ETestCase, PendingTargetError, TestContext, TestResult, TestStatus
from harness.process_runner import run_engine_xvfb


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_rhi_cpp_case(ctx: TestContext, case_id: str, extra_args: list[str] | None = None) -> TestResult:
    exe = ctx.require_cpp_target("foundation_rhi_test")
    args = ["--case", case_id]
    if extra_args:
        args.extend(extra_args)
    res = run_engine_xvfb(exe, args, cwd=ctx.repo_root, timeout_s=30.0, gl_backend=ctx.gl_backend)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-500:]}",
        )
    return TestResult(TestStatus.PASS, f"{case_id} passed via foundation_rhi_test")


def _run_f5_t1_01(ctx: TestContext) -> TestResult:
    shaders_dir = ctx.require_dir("shaders", "Repository shaders/ directory")
    shader_files = (
        list(shaders_dir.rglob("*.vert"))
        + list(shaders_dir.rglob("*.frag"))
        + list(shaders_dir.rglob("*.comp"))
    )
    try:
        exe = ctx.require_cpp_target("foundation_rhi_test")
        if not shader_files:
            return TestResult(TestStatus.FAIL, f"No .vert/.frag/.comp files found under {shaders_dir}")
        return _run_rhi_cpp_case(ctx, "F5_T1_01", ["--shaders-dir", str(shaders_dir)])
    except PendingTargetError:
        binary = ctx.require_binary()
        if not shader_files:
            return TestResult(TestStatus.FAIL, f"No .vert/.frag/.comp files found under {shaders_dir}")
        res = run_engine_xvfb(binary, ["--verify-only"], cwd=ctx.repo_root, timeout_s=30.0, gl_backend=ctx.gl_backend)
        if res.timed_out or _is_crash(res) or res.returncode != 0:
            return TestResult(
                TestStatus.FAIL,
                f"Shader verification via RealityTransformer --verify-only failed: {(res.stderr or res.stdout)[-400:]}",
            )
        return TestResult(TestStatus.PASS, f"Verified {len(shader_files)} shader files via --verify-only")


def _run_f5_t1_02(ctx: TestContext) -> TestResult:
    return _run_rhi_cpp_case(ctx, "F5_T1_02")


def _run_f5_t1_03(ctx: TestContext) -> TestResult:
    return _run_rhi_cpp_case(ctx, "F5_T1_03")


def _run_f5_t1_04(ctx: TestContext) -> TestResult:
    return _run_rhi_cpp_case(ctx, "F5_T1_04")


def _run_f5_t1_05(ctx: TestContext) -> TestResult:
    return _run_rhi_cpp_case(ctx, "F5_T1_05")


def _run_f5_t2_01(ctx: TestContext) -> TestResult:
    return _run_rhi_cpp_case(ctx, "F5_T2_01")


def _run_f5_t2_02(ctx: TestContext) -> TestResult:
    return _run_rhi_cpp_case(ctx, "F5_T2_02")


def _run_f5_t2_03(ctx: TestContext) -> TestResult:
    return _run_rhi_cpp_case(ctx, "F5_T2_03")


def _run_f5_t2_04(ctx: TestContext) -> TestResult:
    return _run_rhi_cpp_case(ctx, "F5_T2_04")


def _run_f5_t2_05(ctx: TestContext) -> TestResult:
    return _run_rhi_cpp_case(ctx, "F5_T2_05")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F5_T1_01", "All .vert/.frag/.comp shaders under shaders/ compile and link cleanly", "F5", 1, "foundation", "Compile and link all repository shaders", _run_f5_t1_01),
        E2ETestCase("F5_T1_02", "ShaderPreprocessor resolves #include and injects #line directives", "F5", 1, "foundation", "Verify recursive #include expansion and #line directives", _run_f5_t1_02),
        E2ETestCase("F5_T1_03", "Texture2D creation, resize, and image binding maintain clean GL state", "F5", 1, "foundation", "Verify Texture2D RGBA8/RGBA32F/R32F creation, resize, BindImage", _run_f5_t1_03),
        E2ETestCase("F5_T1_04", "Framebuffer completeness and resize maintain clean GL state", "F5", 1, "foundation", "Verify Framebuffer creation, completeness, and resize", _run_f5_t1_04),
        E2ETestCase("F5_T1_05", "Buffer (UBO/SSBO/VBO/EBO) and VertexArray RAII move & bind work", "F5", 1, "foundation", "Verify RAII move semantics and binding for Buffer & VertexArray", _run_f5_t1_05),
        E2ETestCase("F5_T2_01", "Malformed shader logs exact filename and line number without crash", "F5", 2, "foundation", "Verify GLSL syntax error logs filename and line number", _run_f5_t2_01),
        E2ETestCase("F5_T2_02", "Malformed #include shader attributes error to included filename and line", "F5", 2, "foundation", "Verify #line maps errors inside #include back to included file & line", _run_f5_t2_02),
        E2ETestCase("F5_T2_03", "Missing shader or missing #include recovers cleanly without crash", "F5", 2, "foundation", "Verify missing shader path and missing #include recover cleanly", _run_f5_t2_03),
        E2ETestCase("F5_T2_04", "Circular #include terminates cleanly with diagnostic (no hang)", "F5", 2, "foundation", "Verify circular #include cycle detection terminates cleanly", _run_f5_t2_04),
        E2ETestCase("F5_T2_05", "Shader link error detected, logged with filenames, and recovered cleanly", "F5", 2, "foundation", "Verify GL_LINK_STATUS error detection and logging", _run_f5_t2_05),
    ]
