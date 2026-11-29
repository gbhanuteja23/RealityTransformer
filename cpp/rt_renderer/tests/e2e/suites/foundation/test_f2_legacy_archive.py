"""Foundation Suite — Feature F2: Archive Legacy Samples (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from harness.cmake_probe import fetchcontent_reuse_args, parse_cmake_cache
from harness.e2e_api import E2ETestCase, PendingTargetError, TestContext, TestResult, TestStatus
from harness.process_runner import run_command

LEGACY_PROJECTS = [f"OpenGLProj{i}" for i in range(1, 8)]
FORBIDDEN_DIRS = {"x64", "Debug", "Release", ".vs", "ipch"}
FORBIDDEN_EXTS = {".exe", ".pdb", ".obj", ".ilk", ".idb", ".pch", ".lib", ".dll", ".suo", ".user"}


def _require_legacy_dir(ctx: TestContext) -> Path:
    legacy = ctx.repo_root / "legacy_samples"
    if legacy.is_dir():
        return legacy
    if (ctx.repo_root / "CMakeLists.txt").is_file():
        raise AssertionError(f"Root CMakeLists.txt exists but {legacy} is missing")
    raise PendingTargetError(f"M1 deliverable not present yet: {legacy}")


def _configure_temp_cmake(ctx: TestContext, extra_args: list[str], prefix: str) -> tuple[Path, int, str, str]:
    cmake_exe = shutil.which("cmake")
    if not cmake_exe:
        raise RuntimeError("cmake binary not found on PATH")
    tmp_build = ctx.make_temp_dir(prefix)
    cmd = [cmake_exe, "-S", str(ctx.repo_root), "-B", str(tmp_build)]
    if shutil.which("ninja"):
        cmd.extend(["-G", "Ninja"])
    cmd.extend(fetchcontent_reuse_args(ctx.build_dir))
    cmd.extend(extra_args)
    res = run_command(cmd, cwd=ctx.repo_root, timeout_s=180.0)
    return tmp_build, res.returncode, res.stdout, res.stderr


def _run_f2_t1_01(ctx: TestContext) -> TestResult:
    try:
        legacy = _require_legacy_dir(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))

    problems: list[str] = []
    for proj in LEGACY_PROJECTS:
        pdir = legacy / proj
        if not pdir.is_dir():
            problems.append(f"missing dir {proj}")
            continue
        has_main = any(pdir.rglob("Main.cpp"))
        has_shader = any(pdir.rglob("*.vert")) or any(pdir.rglob("*.frag")) or any(pdir.rglob("*.geom"))
        if not has_main:
            problems.append(f"{proj} missing Main.cpp")
        if not has_shader:
            problems.append(f"{proj} missing lesson shader")

    if problems:
        return TestResult(TestStatus.FAIL, f"Legacy archive incomplete: {problems}")
    return TestResult(TestStatus.PASS, "All 7 legacy projects archived under legacy_samples/ with sources & shaders")


def _run_f2_t1_02(ctx: TestContext) -> TestResult:
    try:
        _require_legacy_dir(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))

    leftovers = [p for p in LEGACY_PROJECTS if (ctx.repo_root / p).exists()]
    if leftovers:
        return TestResult(TestStatus.FAIL, f"Unarchived legacy directories still at repo root: {leftovers}")
    return TestResult(TestStatus.PASS, "Repository root free of OpenGLProj1..7 directories")


def _run_f2_t1_03(ctx: TestContext) -> TestResult:
    try:
        legacy = _require_legacy_dir(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))

    bad_dirs: list[str] = []
    bad_files: list[str] = []
    for item in legacy.rglob("*"):
        if item.is_dir() and item.name in FORBIDDEN_DIRS:
            bad_dirs.append(str(item.relative_to(ctx.repo_root)))
        elif item.is_file() and item.suffix.lower() in FORBIDDEN_EXTS:
            bad_files.append(str(item.relative_to(ctx.repo_root)))

    if bad_dirs or bad_files:
        return TestResult(
            TestStatus.FAIL,
            f"Forbidden build/VS artifacts in legacy_samples/: dirs={bad_dirs[:5]}, files={bad_files[:5]}",
        )
    return TestResult(TestStatus.PASS, "Zero x64/Debug/Release/VS binaries in legacy_samples/")


def _run_f2_t1_04(ctx: TestContext) -> TestResult:
    try:
        legacy = _require_legacy_dir(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))

    dup_libs = [str(p.relative_to(ctx.repo_root)) for p in legacy.rglob("Libraries") if p.is_dir()]
    if dup_libs:
        return TestResult(TestStatus.FAIL, f"Duplicated Libraries/ directories still exist: {dup_libs}")
    return TestResult(TestStatus.PASS, "Zero duplicated Libraries/ directories under legacy_samples/")


def _run_f2_t1_05(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    tmp_build, rc, stdout, stderr = _configure_temp_cmake(ctx, [], "f2_t1_05_")
    if rc != 0:
        return TestResult(TestStatus.FAIL, f"Default CMake configure failed (rc={rc}): {(stderr or stdout)[-400:]}")
    cache = parse_cmake_cache(tmp_build / "CMakeCache.txt")
    val = cache.get("REALITY_BUILD_LEGACY_SAMPLES")
    if val != "OFF":
        return TestResult(TestStatus.FAIL, f"Expected REALITY_BUILD_LEGACY_SAMPLES=OFF, got {val!r}")
    return TestResult(TestStatus.PASS, "REALITY_BUILD_LEGACY_SAMPLES defaults to OFF in CMakeCache.txt")


def _find_legacy_targets_in_build(tmp_build: Path) -> list[str]:
    found: list[str] = []
    ninja_file = tmp_build / "build.ninja"
    if ninja_file.is_file():
        for line in ninja_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("build ") and ("OpenGLProj" in line or "legacy_" in line):
                found.append(line.split(":", 1)[0])
        return found
    cmake_exe = shutil.which("cmake")
    if cmake_exe:
        res = run_command([cmake_exe, "--build", str(tmp_build), "--target", "help"], timeout_s=30.0)
        for line in res.stdout.splitlines():
            if "OpenGLProj" in line or "legacy_" in line:
                found.append(line.strip())
    return found


def _run_f2_t2_01(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    tmp_build, rc, stdout, stderr = _configure_temp_cmake(ctx, [], "f2_t2_01_")
    if rc != 0:
        return TestResult(TestStatus.FAIL, f"CMake configure failed (rc={rc}): {(stderr or stdout)[-400:]}")
    legacy_targets = _find_legacy_targets_in_build(tmp_build)
    if legacy_targets:
        return TestResult(TestStatus.FAIL, f"Legacy targets appeared in default build graph: {legacy_targets[:5]}")
    return TestResult(TestStatus.PASS, "Zero legacy targets scheduled in default CMake build graph")


def _run_f2_t2_02(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    tmp_build, rc, stdout, stderr = _configure_temp_cmake(ctx, ["-DREALITY_BUILD_LEGACY_SAMPLES=OFF"], "f2_t2_02_")
    if rc != 0:
        return TestResult(TestStatus.FAIL, f"Configure with -DREALITY_BUILD_LEGACY_SAMPLES=OFF failed: {(stderr or stdout)[-400:]}")
    cache = parse_cmake_cache(tmp_build / "CMakeCache.txt")
    if cache.get("REALITY_BUILD_LEGACY_SAMPLES") != "OFF":
        return TestResult(TestStatus.FAIL, f"Cache mismatch: {cache.get('REALITY_BUILD_LEGACY_SAMPLES')!r}")
    legacy_targets = _find_legacy_targets_in_build(tmp_build)
    if legacy_targets:
        return TestResult(TestStatus.FAIL, f"Legacy targets found when OFF: {legacy_targets[:5]}")
    return TestResult(TestStatus.PASS, "Explicit -DREALITY_BUILD_LEGACY_SAMPLES=OFF leaves build graph clean")


def _run_f2_t2_03(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    tmp_build, rc, stdout, stderr = _configure_temp_cmake(ctx, ["-DREALITY_BUILD_LEGACY_SAMPLES=ON"], "f2_t2_03_")
    combined_raw = stdout + "\n" + stderr
    combined = combined_raw.lower()

    syntax_markers = (
        "unknown cmake command",
        "syntax error",
        "parse error",
        "not given a binary",
        "which is not an existing directory",
        "cannot find source file",
    )
    if any(tok in combined for tok in syntax_markers):
        return TestResult(
            TestStatus.FAIL,
            f"Broken CMake syntax/command on LEGACY_SAMPLES=ON: {combined_raw.strip()[-400:]}",
        )

    if rc == 0:
        if "cmake error" in combined:
            return TestResult(
                TestStatus.FAIL,
                f"CMake emitted error on LEGACY_SAMPLES=ON: {combined_raw.strip()[-400:]}",
            )
        return TestResult(TestStatus.PASS, "CMake configured cleanly with -DREALITY_BUILD_LEGACY_SAMPLES=ON")

    # Non-zero exit allowed ONLY for an explicit documented message(FATAL_ERROR ...) guard
    guard_re = re.compile(
        r"cmake error at [^\n]+\(message\):[^\n]*\n\s*[^\n]*\b(archived|windows[- ]only|unsupported)\b",
        re.IGNORECASE,
    )
    if guard_re.search(combined_raw):
        return TestResult(TestStatus.PASS, "CMake emitted explicit documented guard for LEGACY_SAMPLES=ON")
    return TestResult(
        TestStatus.FAIL,
        f"Unhandled CMake error on LEGACY_SAMPLES=ON (rc={rc}): {combined_raw.strip()[-400:]}",
    )


def _run_f2_t2_04(ctx: TestContext) -> TestResult:
    try:
        legacy = _require_legacy_dir(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))

    required_assets = [
        legacy / "OpenGLProj1" / "0-Pictures_Videos",
        legacy / "OpenGLProj6" / "models" / "hal_tejas",
        legacy / "OpenGLProj7" / "0-Pictures_Videos" / "Fog-Effect-using-Depth-Buffer-Output.png",
    ]
    missing = [str(p.relative_to(ctx.repo_root)) for p in required_assets if not p.exists()]
    if missing:
        return TestResult(TestStatus.FAIL, f"Missing preserved legacy assets: {missing}")
    return TestResult(TestStatus.PASS, "Creative assets (screenshots and hal_tejas model) preserved in legacy_samples/")


def _run_f2_t2_05(ctx: TestContext) -> TestResult:
    try:
        legacy = _require_legacy_dir(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))

    git_exe = shutil.which("git")
    tracked_bad: list[str] = []
    if git_exe:
        res = run_command([git_exe, "-C", str(ctx.repo_root), "ls-files", "legacy_samples/"], timeout_s=20.0)
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                parts = Path(line).parts
                if any(d in parts for d in FORBIDDEN_DIRS) or "Libraries" in parts:
                    tracked_bad.append(line)
                elif Path(line).suffix.lower() in FORBIDDEN_EXTS:
                    tracked_bad.append(line)

    fs_bad = [
        str(p.relative_to(ctx.repo_root))
        for p in legacy.rglob("*")
        if (p.is_dir() and (p.name in FORBIDDEN_DIRS or p.name == "Libraries"))
        or (p.is_file() and p.suffix.lower() in FORBIDDEN_EXTS)
    ]
    if tracked_bad or fs_bad:
        return TestResult(TestStatus.FAIL, f"Binary/vendor artifacts remain: tracked={tracked_bad[:5]}, fs={fs_bad[:5]}")
    return TestResult(TestStatus.PASS, "Git index and filesystem under legacy_samples/ contain zero binary/Libraries artifacts")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F2_T1_01", "OpenGLProj1-7 archived under legacy_samples/", "F2", 1, "foundation", "Verify OpenGLProj1..7 exist under legacy_samples/ with sources & shaders", _run_f2_t1_01),
        E2ETestCase("F2_T1_02", "Repo root free of unarchived OpenGLProj1-7 directories", "F2", 1, "foundation", "Verify repo root no longer hosts OpenGLProj1..7", _run_f2_t1_02),
        E2ETestCase("F2_T1_03", "Binaries, x64/, Debug/, and VS cache files excluded", "F2", 1, "foundation", "Verify zero x64/Debug/Release/binary artifacts in legacy_samples/", _run_f2_t1_03),
        E2ETestCase("F2_T1_04", "Duplicated per-lesson Libraries/ directories stripped", "F2", 1, "foundation", "Verify zero Libraries/ folders in legacy_samples/", _run_f2_t1_04),
        E2ETestCase("F2_T1_05", "REALITY_BUILD_LEGACY_SAMPLES defaults to OFF in CMake", "F2", 1, "foundation", "Verify default CMake cache has REALITY_BUILD_LEGACY_SAMPLES=OFF", _run_f2_t1_05),
        E2ETestCase("F2_T2_01", "Legacy targets excluded from default CMake build graph", "F2", 2, "foundation", "Verify zero OpenGLProj* or legacy_* targets in default build", _run_f2_t2_01),
        E2ETestCase("F2_T2_02", "Explicit -DREALITY_BUILD_LEGACY_SAMPLES=OFF leaves default build clean", "F2", 2, "foundation", "Verify explicit OFF option produces clean build graph", _run_f2_t2_02),
        E2ETestCase("F2_T2_03", "Toggling -DREALITY_BUILD_LEGACY_SAMPLES=ON handled cleanly", "F2", 2, "foundation", "Verify CMake handles LEGACY_SAMPLES=ON without syntax/path error", _run_f2_t2_03),
        E2ETestCase("F2_T2_04", "Legacy creative assets (screenshots, hal_tejas model) preserved", "F2", 2, "foundation", "Verify screenshots and hal_tejas model remain intact", _run_f2_t2_04),
        E2ETestCase("F2_T2_05", "No tracked or untracked binary artifacts under legacy_samples/", "F2", 2, "foundation", "Verify git ls-files and filesystem hygiene under legacy_samples/", _run_f2_t2_05),
    ]
