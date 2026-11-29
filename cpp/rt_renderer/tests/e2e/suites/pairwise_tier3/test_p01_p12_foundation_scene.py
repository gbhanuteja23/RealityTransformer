"""Pairwise Tier 3 Suite — M1 + M2 Cross-Feature Pairwise Tests (P01..P12)."""

from __future__ import annotations

import os
import re
import shutil
import signal
from pathlib import Path

from harness.cmake_probe import fetchcontent_reuse_args
from harness.e2e_api import E2ETestCase, PendingTargetError, TestContext, TestResult, TestStatus
from harness.process_runner import run_command, run_engine_xvfb

LEGACY_PROJECTS = [f"OpenGLProj{i}" for i in range(1, 8)]
FORBIDDEN_DIRS = {"x64", "Debug", "Release", ".vs", "ipch", "Libraries"}
FORBIDDEN_EXTS = {".exe", ".pdb", ".obj", ".ilk", ".idb", ".pch", ".lib", ".dll", ".suo", ".user"}


def _is_crash(res) -> bool:
    return res.terminated_by_signal in (
        signal.SIGSEGV.value,
        signal.SIGABRT.value,
        signal.SIGILL.value,
        signal.SIGFPE.value,
    )


def _run_m12_case(ctx: TestContext, case_id: str) -> TestResult:
    exe = ctx.require_cpp_target("pairwise_m12_test")
    res = run_engine_xvfb(exe, ["--case", case_id], cwd=ctx.repo_root, timeout_s=45.0, gl_backend=ctx.gl_backend)
    if res.timed_out:
        return TestResult(TestStatus.FAIL, f"{case_id} timed out")
    if _is_crash(res):
        return TestResult(TestStatus.FAIL, f"{case_id} crashed with signal {res.terminated_by_signal}")
    if res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"{case_id} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-400:]}",
        )
    return TestResult(TestStatus.PASS, f"{case_id} passed via pairwise_m12_test")


def _run_p01(ctx: TestContext) -> TestResult:
    map_path = ctx.require_file("docs/MIGRATION_MAP.md", "M1 migration map")
    legacy_dir = ctx.require_dir("legacy_samples", "M1 legacy archive")
    text = map_path.read_text(encoding="utf-8", errors="replace")

    missing_entries: list[str] = []
    for proj in LEGACY_PROJECTS:
        if not re.search(rf"\b{re.escape(proj)}\b", text):
            missing_entries.append(f"{proj} missing in MIGRATION_MAP.md")
        if not (legacy_dir / proj).is_dir():
            missing_entries.append(f"legacy_samples/{proj} missing on disk")
        if (ctx.repo_root / proj).exists():
            missing_entries.append(f"unarchived {proj} still exists at repo root")

    if "hal_tejas" not in text or not (legacy_dir / "OpenGLProj6" / "models" / "hal_tejas").is_dir():
        missing_entries.append("hal_tejas entry/model missing")
    screenshot = legacy_dir / "OpenGLProj7" / "0-Pictures_Videos" / "Fog-Effect-using-Depth-Buffer-Output.png"
    if not screenshot.is_file():
        missing_entries.append("OpenGLProj7 preserved screenshot missing")

    if missing_entries:
        return TestResult(TestStatus.FAIL, f"Migration/archive mismatch: {missing_entries}")

    bad_fs: list[str] = []
    for item in legacy_dir.rglob("*"):
        if item.is_dir() and item.name in FORBIDDEN_DIRS:
            bad_fs.append(str(item.relative_to(ctx.repo_root)))
        elif item.is_file() and item.suffix.lower() in FORBIDDEN_EXTS:
            bad_fs.append(str(item.relative_to(ctx.repo_root)))

    tracked_bad: list[str] = []
    git_exe = shutil.which("git")
    if git_exe:
        git_res = run_command([git_exe, "-C", str(ctx.repo_root), "ls-files", "legacy_samples/"], timeout_s=20.0)
        if git_res.returncode == 0:
            for line in git_res.stdout.splitlines():
                parts = Path(line).parts
                if any(d in parts for d in FORBIDDEN_DIRS) or Path(line).suffix.lower() in FORBIDDEN_EXTS:
                    tracked_bad.append(line)

    if bad_fs or tracked_bad:
        return TestResult(TestStatus.FAIL, f"Forbidden artifacts in legacy_samples/: fs={bad_fs[:5]}, git={tracked_bad[:5]}")

    return TestResult(TestStatus.PASS, "MIGRATION_MAP.md entries match legacy_samples/ with zero binaries or duplicated Libraries")


def _extract_cmake_target_block(cmake_text: str, target_name: str) -> str:
    pat = re.compile(rf"add_library\s*\(\s*{re.escape(target_name)}\b(.*?)\)", re.DOTALL)
    m = pat.search(cmake_text)
    return m.group(1) if m else ""


def _run_p02(ctx: TestContext) -> TestResult:
    map_path = ctx.require_file("docs/MIGRATION_MAP.md", "M1 migration map")
    cmake_path = ctx.require_file("CMakeLists.txt", "Root CMakeLists.txt")
    if ctx.build_dir is None or not (ctx.build_dir / "CMakeCache.txt").is_file():
        raise PendingTargetError("Configured CMake build directory required for P02 library check")

    map_text = map_path.read_text(encoding="utf-8", errors="replace")
    cmake_text = cmake_path.read_text(encoding="utf-8", errors="replace")

    m13_modules = [
        ("src/core", "RealityTransformerCore", "RealityTransformerCore"),
        ("src/rhi", "RealityTransformerRHI", "RealityTransformerRHI"),
        ("src/scene", "RealityTransformerScene", "RealityTransformerScene"),
        ("src/pathtracer", "RealityTransformerPathTracer", "RealityTransformerPathTracer"),
    ]

    problems: list[str] = []
    for src_rel, cmake_tgt, lib_stem in m13_modules:
        if src_rel not in map_text:
            problems.append(f"{src_rel} missing from MIGRATION_MAP.md")
        src_dir = ctx.repo_root / src_rel
        if not src_dir.is_dir():
            problems.append(f"{src_rel} directory missing")
            continue

        block = _extract_cmake_target_block(cmake_text, cmake_tgt)
        if not block:
            problems.append(f"CMake target {cmake_tgt} missing in CMakeLists.txt")
        else:
            for cpp_file in sorted(src_dir.glob("*.cpp")):
                rel_cpp = f"{src_rel}/{cpp_file.name}"
                if rel_cpp not in block and cpp_file.name not in block:
                    problems.append(f"{rel_cpp} not listed under {cmake_tgt}")

        lib_candidates = [
            ctx.build_dir / f"lib{lib_stem}.a",
            ctx.build_dir / f"{lib_stem}.lib",
            ctx.build_dir / "lib" / f"lib{lib_stem}.a",
        ]
        if not any(c.is_file() for c in lib_candidates):
            problems.append(f"Built library for {cmake_tgt} not found in {ctx.build_dir}")

    for sh_rel in ("shaders/common", "shaders/pathtracer"):
        sh_dir = ctx.repo_root / sh_rel
        if not sh_dir.is_dir() or not any(sh_dir.iterdir()):
            problems.append(f"{sh_rel} missing or empty")

    # Only validate M4/M5 modules once they exist in repo/CMakeLists.txt
    optional_modules = [
        ("src/renderer", "RealityTransformerRenderer", "RealityTransformerRenderer"),
        ("src/editor", "RealityTransformerEditor", "RealityTransformerEditor"),
    ]
    for src_rel, cmake_tgt, lib_stem in optional_modules:
        src_dir = ctx.repo_root / src_rel
        block = _extract_cmake_target_block(cmake_text, cmake_tgt)
        if src_dir.is_dir() and block:
            for cpp_file in sorted(src_dir.glob("*.cpp")):
                if cpp_file.name not in block:
                    problems.append(f"{src_rel}/{cpp_file.name} not listed under {cmake_tgt}")
            lib_candidates = [ctx.build_dir / f"lib{lib_stem}.a", ctx.build_dir / f"{lib_stem}.lib"]
            if not any(c.is_file() for c in lib_candidates):
                problems.append(f"Built library for {cmake_tgt} not found in {ctx.build_dir}")

    if problems:
        return TestResult(TestStatus.FAIL, f"Module/CMake/build mismatch: {problems[:6]}")
    return TestResult(TestStatus.PASS, "All migrated M1-M3 src/ and shaders/ modules match CMakeLists.txt and built libraries")


def _resolve_fetchcontent_reuse_args(ctx: TestContext) -> list[str]:
    reuse_args = fetchcontent_reuse_args(ctx.build_dir)
    if reuse_args:
        return reuse_args

    known_deps = ("GLFW", "GLM", "IMGUI", "TINYOBJLOADER", "NLOHMANN_JSON")
    source_dirs: dict[str, str] = {}

    if ctx.probe is not None and isinstance(getattr(ctx.probe, "cmake_cache", None), dict):
        for key, val in ctx.probe.cmake_cache.items():
            if not key.startswith("FETCHCONTENT_SOURCE_DIR_") or not val:
                continue
            dep_key = key[len("FETCHCONTENT_SOURCE_DIR_") :]
            p = Path(val)
            if p.is_dir() and any(p.iterdir()):
                source_dirs[dep_key] = str(p)

    # Supplement any missing deps from repo_root/build/_deps if still incomplete
    if not all(dep in source_dirs for dep in known_deps):
        for arg in fetchcontent_reuse_args(ctx.repo_root / "build"):
            if arg.startswith("-DFETCHCONTENT_SOURCE_DIR_") and "=" in arg:
                lhs, val = arg[2:].split("=", 1)
                dep_key = lhs[len("FETCHCONTENT_SOURCE_DIR_") :]
                source_dirs.setdefault(dep_key, val)

    if not source_dirs:
        return []

    args = [f"-DFETCHCONTENT_SOURCE_DIR_{dep}={path}" for dep, path in sorted(source_dirs.items())]
    args.append("-DFETCHCONTENT_UPDATES_DISCONNECTED=ON")
    if all(dep in source_dirs for dep in known_deps):
        args.append("-DFETCHCONTENT_FULLY_DISCONNECTED=ON")
    return args


def _run_p03(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "Root CMakeLists.txt")
    ctx.require_dir("legacy_samples", "Archived legacy_samples")
    cmake_exe = shutil.which("cmake")
    if not cmake_exe:
        return TestResult(TestStatus.FAIL, "cmake not found on PATH")

    reuse_args = _resolve_fetchcontent_reuse_args(ctx)
    gen_args = ["-G", "Ninja"] if shutil.which("ninja") else []

    # 1. Configure with REALITY_BUILD_LEGACY_SAMPLES=OFF
    off_dir = ctx.make_temp_dir("p03_off_")
    off_cmd = [
        cmake_exe, "-S", str(ctx.repo_root), "-B", str(off_dir),
        *gen_args, "-DCMAKE_BUILD_TYPE=Release",
        "-DREALITY_BUILD_LEGACY_SAMPLES=OFF",
        *reuse_args,
    ]
    res_off = run_command(off_cmd, cwd=ctx.repo_root, timeout_s=180.0)
    if res_off.timed_out:
        return TestResult(TestStatus.FAIL, f"Configure OFF timed out after {res_off.duration_s:.1f}s")
    if res_off.returncode != 0:
        return TestResult(TestStatus.FAIL, f"Configure OFF failed: {(res_off.stderr or res_off.stdout)[-400:]}")

    ninja_file = off_dir / "build.ninja"
    if ninja_file.is_file():
        legacy_lines = [
            ln for ln in ninja_file.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.startswith("build ") and ("legacy_OpenGLProj" in ln or "OpenGLProj" in ln)
        ]
        if legacy_lines:
            return TestResult(TestStatus.FAIL, f"Legacy targets found when OFF: {legacy_lines[:3]}")

    # 2. Configure with REALITY_BUILD_LEGACY_SAMPLES=ON and build Core + legacy samples simultaneously
    on_dir = ctx.make_temp_dir("p03_on_")
    on_cmd = [
        cmake_exe, "-S", str(ctx.repo_root), "-B", str(on_dir),
        *gen_args, "-DCMAKE_BUILD_TYPE=Release",
        "-DREALITY_BUILD_LEGACY_SAMPLES=ON",
        *reuse_args,
    ]
    res_on = run_command(on_cmd, cwd=ctx.repo_root, timeout_s=180.0)
    if res_on.timed_out:
        return TestResult(TestStatus.FAIL, f"Configure ON timed out after {res_on.duration_s:.1f}s")
    if res_on.returncode != 0:
        return TestResult(TestStatus.FAIL, f"Configure ON failed: {(res_on.stderr or res_on.stdout)[-400:]}")

    jobs = min(os.cpu_count() or 4, 4)
    bld_res = run_command(
        [
            cmake_exe, "--build", str(on_dir),
            "--target", "RealityTransformerCore", "legacy_OpenGLProj1", "legacy_OpenGLProj6",
            "--parallel", str(jobs),
        ],
        cwd=ctx.repo_root,
        timeout_s=600.0,
    )
    if bld_res.timed_out:
        return TestResult(
            TestStatus.FAIL,
            f"Simultaneous build (Core + legacy_OpenGLProj1 + legacy_OpenGLProj6) timed out after {bld_res.duration_s:.1f}s",
        )
    if bld_res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"Simultaneous build (Core + legacy_OpenGLProj1 + legacy_OpenGLProj6) failed: {(bld_res.stderr or bld_res.stdout)[-500:]}",
        )

    return TestResult(TestStatus.PASS, "REALITY_BUILD_LEGACY_SAMPLES=OFF/ON toggled and built Core + legacy samples cleanly")


def _run_p04(ctx: TestContext) -> TestResult:
    binary = ctx.require_binary()
    exe = ctx.require_cpp_target("pairwise_m12_test")

    cli_res = run_engine_xvfb(binary, ["--verify-only"], cwd=ctx.repo_root, timeout_s=30.0, gl_backend=ctx.gl_backend)
    if cli_res.timed_out or _is_crash(cli_res) or cli_res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"RealityTransformer --verify-only failed (rc={cli_res.returncode}): {(cli_res.stderr or cli_res.stdout)[-400:]}",
        )

    cpp_res = run_engine_xvfb(exe, ["--case", "P04"], cwd=ctx.repo_root, timeout_s=30.0, gl_backend=ctx.gl_backend)
    if cpp_res.timed_out or _is_crash(cpp_res) or cpp_res.returncode != 0:
        return TestResult(
            TestStatus.FAIL,
            f"pairwise_m12_test --case P04 failed (rc={cpp_res.returncode}): {(cpp_res.stderr or cpp_res.stdout)[-400:]}",
        )

    return TestResult(TestStatus.PASS, "RealityTransformer --verify-only and GL 4.6 Core Window context verified under Xvfb")


def _run_p05(ctx: TestContext) -> TestResult:
    return _run_m12_case(ctx, "P05")


def _run_p07(ctx: TestContext) -> TestResult:
    return _run_m12_case(ctx, "P07")


def _run_p08(ctx: TestContext) -> TestResult:
    return _run_m12_case(ctx, "P08")


def _run_p09(ctx: TestContext) -> TestResult:
    return _run_m12_case(ctx, "P09")


def _run_p10(ctx: TestContext) -> TestResult:
    return _run_m12_case(ctx, "P10")


def _run_p12(ctx: TestContext) -> TestResult:
    return _run_m12_case(ctx, "P12")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase(
            "P01",
            "Migration map entries match archived legacy_samples/ with zero binaries",
            "F1",
            3,
            "pairwise_tier3",
            "Verify MIGRATION_MAP.md entries resolve under legacy_samples/ with zero binaries or duplicated Libraries",
            _run_p01,
            features=("F1", "F2"),
        ),
        E2ETestCase(
            "P02",
            "Migrated src/ and shaders/ paths match CMake targets and compile",
            "F1",
            3,
            "pairwise_tier3",
            "Verify MIGRATION_MAP.md modules match CMakeLists.txt targets and built libraries",
            _run_p02,
            features=("F1", "F3"),
        ),
        E2ETestCase(
            "P03",
            "REALITY_BUILD_LEGACY_SAMPLES=ON/OFF toggles cleanly without symbol collisions",
            "F2",
            3,
            "pairwise_tier3",
            "Verify toggling REALITY_BUILD_LEGACY_SAMPLES OFF/ON builds engine and legacy targets cleanly",
            _run_p03,
            features=("F2", "F3"),
        ),
        E2ETestCase(
            "P04",
            "Built binary creates GL 4.6 Core context under Xvfb and exits 0",
            "F3",
            3,
            "pairwise_tier3",
            "Verify RealityTransformer --verify-only and GL 4.6 Core context creation under Xvfb",
            _run_p04,
            features=("F3", "F4"),
        ),
        E2ETestCase(
            "P05",
            "Window + GLCheck + ShaderPreprocessor catch injected #include error with filename/line in Logger",
            "F4",
            3,
            "pairwise_tier3",
            "Verify injected #include GLSL error reports filename and line in both error log and Logger sink",
            _run_p05,
            features=("F4", "F5"),
        ),
        E2ETestCase(
            "P07",
            "Scene hierarchy update + Camera::UpdateFromInput maintains consistent matrices and dirty flag",
            "F6",
            3,
            "pairwise_tier3",
            "Verify 3-level entity hierarchy world matrices and camera inverse/dirty-flag invariants",
            _run_p07,
            features=("F6", "F7"),
        ),
        E2ETestCase(
            "P08",
            "Input simulation drives Camera fly-look and triggers Camera::IsDirty()",
            "F4",
            3,
            "pairwise_tier3",
            "Verify Input keyboard/RMB/scroll injection updates Camera, clamps pitch, and sets dirty flag",
            _run_p08,
            features=("F4", "F7"),
        ),
        E2ETestCase(
            "P09",
            "Multi-entity Transform propagates to Mesh bounds and Material bindings",
            "F6",
            3,
            "pairwise_tier3",
            "Verify parent-child transforms propagate to world AABBs while preserving Mesh VAO and Material bindings",
            _run_p09,
            features=("F6", "F8"),
        ),
        E2ETestCase(
            "P10",
            "SceneSerializer JSON round-trip preserves entity transforms and parent-child relations",
            "F6",
            3,
            "pairwise_tier3",
            "Verify SaveToFile/LoadFromFile round-trip preserves hierarchy, world transforms, camera, and environment",
            _run_p10,
            features=("F6", "F9"),
        ),
        E2ETestCase(
            "P12",
            "ModelLoader loads PBR Showcase .obj/.mtl with zero missing materials",
            "F9",
            3,
            "pairwise_tier3",
            "Verify all PBR Showcase .obj/.mtl assets load with valid materials, non-degenerate tris, and unit normals",
            _run_p12,
            features=("F9", "F10"),
        ),
    ]
