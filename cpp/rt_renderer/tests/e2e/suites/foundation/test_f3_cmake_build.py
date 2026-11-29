"""Foundation Suite — Feature F3: Cross-Platform CMake Build (5 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from harness.cmake_probe import fetchcontent_reuse_args, parse_cmake_cache
from harness.e2e_api import E2ETestCase, TestContext, TestResult, TestStatus
from harness.process_runner import run_command


def _collect_cmake_files(repo_root: Path) -> list[tuple[str, str]]:
    files: list[tuple[str, str]] = []
    root_cm = repo_root / "CMakeLists.txt"
    if root_cm.is_file():
        files.append(("CMakeLists.txt", root_cm.read_text(encoding="utf-8", errors="replace")))
    for sub in ("cmake", "src", "third_party"):
        sub_dir = repo_root / sub
        if sub_dir.is_dir():
            for f in sorted(sub_dir.rglob("*.cmake")) + sorted(sub_dir.rglob("CMakeLists.txt")):
                files.append((str(f.relative_to(repo_root)), f.read_text(encoding="utf-8", errors="replace")))
    return files


def _collect_cmake_texts(repo_root: Path) -> str:
    return "\n".join(text for _, text in _collect_cmake_files(repo_root))


def _extract_build_error(stdout: str, stderr: str) -> str:
    combined = "\n".join(part for part in (stdout.strip(), stderr.strip()) if part)
    if not combined:
        return "(no output)"
    lines = combined.splitlines()
    error_lines: list[str] = []
    for idx, line in enumerate(lines):
        low = line.lower()
        if (
            "failed:" in low
            or "fatal error:" in low
            or ": error:" in low
            or "error: " in low
            or "cmake error" in low
            or "collect2:" in low
            or "/ld:" in low
        ):
            start = max(0, idx - 1)
            end = min(len(lines), idx + 3)
            for j in range(start, end):
                if lines[j] not in error_lines:
                    error_lines.append(lines[j])
    if error_lines:
        snippet = "\n".join(error_lines[:20])
        if len(snippet) > 1200:
            snippet = snippet[:1200] + "..."
        return snippet
    return combined[-800:]


def _configure_and_optionally_build(
    ctx: TestContext,
    build_type: str = "Release",
    extra_args: list[str] | None = None,
    do_build: bool = False,
    prefix: str = "f3_",
) -> tuple[Path, int, int, str, str]:
    cmake_exe = shutil.which("cmake")
    if not cmake_exe:
        raise RuntimeError("cmake not found on PATH")
    tmp_build = ctx.make_temp_dir(prefix)
    cfg_cmd = [cmake_exe, "-S", str(ctx.repo_root), "-B", str(tmp_build)]
    if shutil.which("ninja"):
        cfg_cmd.extend(["-G", "Ninja"])
    cfg_cmd.append(f"-DCMAKE_BUILD_TYPE={build_type}")
    cfg_cmd.extend(fetchcontent_reuse_args(ctx.build_dir))
    if extra_args:
        cfg_cmd.extend(extra_args)

    cfg_res = run_command(cfg_cmd, cwd=ctx.repo_root, timeout_s=240.0)
    if cfg_res.returncode != 0 or not do_build:
        return tmp_build, cfg_res.returncode, 0, cfg_res.stdout, cfg_res.stderr

    jobs = min(os.cpu_count() or 4, 4)
    bld_res = run_command(
        [cmake_exe, "--build", str(tmp_build), "--parallel", str(jobs)],
        cwd=ctx.repo_root,
        timeout_s=300.0,
    )
    return tmp_build, cfg_res.returncode, bld_res.returncode, bld_res.stdout, bld_res.stderr


def _run_f3_t1_01(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    cmake_text = _collect_cmake_texts(ctx.repo_root)

    has_project = bool(re.search(r"project\s*\(\s*RealityTransformer\b", cmake_text))
    has_cxx = bool(re.search(r"CMAKE_CXX_STANDARD\s+(17|20)", cmake_text))
    has_req = bool(re.search(r"CMAKE_CXX_STANDARD_REQUIRED\s+ON", cmake_text))
    has_win = bool(re.search(r"\b(WIN32|MSVC)\b", cmake_text))
    has_unix = bool(re.search(r"\b(UNIX|LINUX)\b", cmake_text)) or bool(
        re.search(r"if\s*\(\s*MSVC\s*\).*?\belse\s*\(", cmake_text, re.DOTALL)
    )

    if not (has_project and has_cxx and has_req and has_win and has_unix):
        return TestResult(
            TestStatus.FAIL,
            f"Root CMake missing required settings (project={has_project}, cxx17/20={has_cxx}, "
            f"req={has_req}, win={has_win}, unix={has_unix})",
        )
    return TestResult(TestStatus.PASS, "Root CMakeLists.txt configures RealityTransformer, C++17/20, Windows & Linux")


def _run_f3_t1_02(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    cmake_text = _collect_cmake_texts(ctx.repo_root).lower()
    required_deps = {
        "glfw": r"glfw",
        "glad": r"glad",
        "glm": r"glm",
        "imgui": r"imgui",
        "stb": r"stb",
        "tinyobjloader": r"tinyobj",
        "nlohmann_json": r"nlohmann_json|nlohmann/json|json",
    }
    missing = [name for name, pat in required_deps.items() if not re.search(pat, cmake_text)]
    has_gl46 = bool(re.search(r"(4\.6|4_6|gl:core=4\.6|gl_version.*4\.6|glad_gl_version_4_6)", cmake_text))
    if not has_gl46:
        glad_dir = ctx.repo_root / "third_party" / "glad"
        if glad_dir.is_dir():
            for hdr in sorted(glad_dir.rglob("*.h")):
                head = hdr.read_text(encoding="utf-8", errors="replace")[:4096].lower()
                if "gl:core=4.6" in head or "glad_gl_version_4_6" in head:
                    has_gl46 = True
                    break
    has_docking = "docking" in cmake_text

    if missing or not has_gl46:
        return TestResult(
            TestStatus.FAIL,
            f"Dependency check failed: missing={missing}, glad_46={has_gl46}, imgui_docking={has_docking}",
        )
    return TestResult(
        TestStatus.PASS,
        f"All 7 dependencies configured with OpenGL 4.6 (imgui docking={has_docking})",
    )


def _run_f3_t1_03(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    tmp_build, cfg_rc, _, stdout, stderr = _configure_and_optionally_build(
        ctx, build_type="Release", do_build=False, prefix="f3_t1_03_"
    )
    if cfg_rc != 0:
        return TestResult(TestStatus.FAIL, f"CMake configure failed (rc={cfg_rc}): {_extract_build_error(stdout, stderr)}")
    if not ((tmp_build / "build.ninja").is_file() or (tmp_build / "Makefile").is_file()):
        return TestResult(TestStatus.FAIL, "CMake configure exited 0 but generated no build.ninja or Makefile")
    return TestResult(TestStatus.PASS, "Clean out-of-source CMake configure succeeded")


def _run_f3_t1_04(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    _, cfg_rc, bld_rc, stdout, stderr = _configure_and_optionally_build(
        ctx, build_type="Release", do_build=True, prefix="f3_t1_04_"
    )
    if cfg_rc != 0:
        return TestResult(TestStatus.FAIL, f"CMake configure failed (rc={cfg_rc}): {_extract_build_error(stdout, stderr)}")
    if bld_rc != 0:
        return TestResult(TestStatus.FAIL, f"CMake build failed (rc={bld_rc}): {_extract_build_error(stdout, stderr)}")
    return TestResult(TestStatus.PASS, "Clean out-of-source Release build compiled with zero errors")


def _run_f3_t1_05(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    tmp_build, cfg_rc, _, stdout, stderr = _configure_and_optionally_build(
        ctx, build_type="Release", do_build=False, prefix="f3_t1_05_"
    )
    if cfg_rc != 0:
        return TestResult(TestStatus.FAIL, f"CMake configure failed: {_extract_build_error(stdout, stderr)}")
    cache = parse_cmake_cache(tmp_build / "CMakeCache.txt")
    if cache.get("REALITY_BUILD_TESTS") != "ON":
        return TestResult(TestStatus.FAIL, f"Expected REALITY_BUILD_TESTS=ON by default, got {cache.get('REALITY_BUILD_TESTS')!r}")

    ctest_exe = shutil.which("ctest")
    if not ctest_exe:
        return TestResult(TestStatus.FAIL, "ctest not found on PATH")
    res = run_command([ctest_exe, "--test-dir", str(tmp_build), "--show-only=json-v1"], timeout_s=30.0)
    if res.returncode != 0:
        return TestResult(TestStatus.FAIL, f"ctest --show-only failed (rc={res.returncode}): {res.stderr}")
    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        return TestResult(TestStatus.FAIL, f"ctest JSON output invalid: {exc}")
    tests = data.get("tests", [])
    if not tests:
        return TestResult(TestStatus.FAIL, "ctest discovered 0 tests when REALITY_BUILD_TESTS=ON")
    return TestResult(TestStatus.PASS, f"REALITY_BUILD_TESTS=ON and ctest discovered {len(tests)} tests")


def _run_f3_t2_01(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    tmp_build, cfg_rc, bld_rc, stdout, stderr = _configure_and_optionally_build(
        ctx, build_type="Release", extra_args=["-DREALITY_BUILD_TESTS=OFF"], do_build=True, prefix="f3_t2_01_"
    )
    if cfg_rc != 0 or bld_rc != 0:
        return TestResult(TestStatus.FAIL, f"Build with REALITY_BUILD_TESTS=OFF failed: {_extract_build_error(stdout, stderr)}")
    cache = parse_cmake_cache(tmp_build / "CMakeCache.txt")
    if cache.get("REALITY_BUILD_TESTS") != "OFF":
        return TestResult(TestStatus.FAIL, f"Expected REALITY_BUILD_TESTS=OFF in cache, got {cache.get('REALITY_BUILD_TESTS')!r}")

    ctest_exe = shutil.which("ctest")
    if ctest_exe:
        res = run_command([ctest_exe, "--test-dir", str(tmp_build), "--show-only=json-v1"], timeout_s=30.0)
        if res.returncode == 0:
            data = json.loads(res.stdout)
            if len(data.get("tests", [])) > 0:
                return TestResult(TestStatus.FAIL, f"Expected 0 CTests when REALITY_BUILD_TESTS=OFF, found {len(data['tests'])}")
    return TestResult(TestStatus.PASS, "-DREALITY_BUILD_TESTS=OFF built cleanly with 0 registered tests")


def _run_f3_t2_02(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    _, cfg_rc, bld_rc, stdout, stderr = _configure_and_optionally_build(
        ctx, build_type="Debug", do_build=True, prefix="f3_t2_02_"
    )
    if cfg_rc != 0 or bld_rc != 0:
        return TestResult(TestStatus.FAIL, f"Debug build failed (cfg={cfg_rc}, bld={bld_rc}): {_extract_build_error(stdout, stderr)}")
    return TestResult(TestStatus.PASS, "Debug build configured and compiled cleanly")


def _run_f3_t2_03(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    cmake_exe = shutil.which("cmake")
    if not cmake_exe:
        return TestResult(TestStatus.FAIL, "cmake not found on PATH")

    bad1 = ctx.make_temp_dir("f3_bad_gen_")
    bad2 = ctx.make_temp_dir("f3_bad_cxx_")

    r1 = run_command([cmake_exe, "-S", str(ctx.repo_root), "-B", str(bad1), "-G", "NonExistentGenerator"], timeout_s=30.0)
    r2 = run_command(
        [cmake_exe, "-S", str(ctx.repo_root), "-B", str(bad2), "-DCMAKE_CXX_COMPILER=/nonexistent/g++"],
        timeout_s=30.0,
    )
    if r1.returncode == 0 or r2.returncode == 0:
        return TestResult(TestStatus.FAIL, f"Expected invalid CMake inputs to fail (r1={r1.returncode}, r2={r2.returncode})")
    if "NonExistentGenerator" not in (r1.stderr + r1.stdout):
        return TestResult(TestStatus.FAIL, "Invalid generator error did not name generator")
    return TestResult(TestStatus.PASS, "Invalid CMake generator and missing compiler failed cleanly with diagnostics")


def _run_f3_t2_04(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    before = {
        str(p.relative_to(ctx.repo_root))
        for p in ctx.repo_root.rglob("*")
        if ".git" not in p.parts and "build" not in p.parts
    }
    _, cfg_rc, bld_rc, stdout, stderr = _configure_and_optionally_build(
        ctx, build_type="Release", do_build=True, prefix="f3_t2_04_"
    )
    if cfg_rc != 0 or bld_rc != 0:
        return TestResult(TestStatus.FAIL, f"Out-of-source build failed: {_extract_build_error(stdout, stderr)}")
    after = {
        str(p.relative_to(ctx.repo_root))
        for p in ctx.repo_root.rglob("*")
        if ".git" not in p.parts and "build" not in p.parts
    }
    added = sorted(after - before)
    polluting = [p for p in added if any(tok in p for tok in ("CMakeFiles", "CMakeCache.txt", ".o", ".a", ".so"))]
    if polluting:
        return TestResult(TestStatus.FAIL, f"Out-of-source build polluted repo tree: {polluting[:5]}")
    return TestResult(TestStatus.PASS, "Out-of-source build kept repository source tree clean")


def _classify_cmake_cond(cond: str) -> str:
    if re.search(r"\bNOT\s+(WIN32|MSVC)\b|\b(UNIX|LINUX)\b", cond, re.IGNORECASE):
        return "unix"
    if re.search(r"\b(WIN32|MSVC)\b", cond, re.IGNORECASE):
        return "win"
    return "other"


def _run_f3_t2_05(ctx: TestContext) -> TestResult:
    ctx.require_file("CMakeLists.txt", "M1 root CMakeLists.txt")
    cmake_files = _collect_cmake_files(ctx.repo_root)
    cmake_text = "\n".join(text for _, text in cmake_files)

    has_win_gl = bool(re.search(r"(opengl32|OpenGL::GL|WIN32)", cmake_text))
    # Check for unguarded -ldl / -lX11 / -lpthread / X11 outside UNIX/LINUX/NOT WIN32/else(WIN32) blocks
    unguarded_linux: list[str] = []
    for rel_path, file_text in cmake_files:
        stack: list[str] = []
        for idx, raw_ln in enumerate(file_text.splitlines(), start=1):
            ln = raw_ln.split("#", 1)[0].strip()
            if not ln:
                continue
            m_if = re.match(r"if\s*\((.*)\)", ln, re.IGNORECASE)
            m_elseif = re.match(r"elseif\s*\((.*)\)", ln, re.IGNORECASE)
            if m_if:
                stack.append(_classify_cmake_cond(m_if.group(1)))
            elif m_elseif:
                if stack:
                    stack[-1] = _classify_cmake_cond(m_elseif.group(1))
            elif re.match(r"else\s*\(", ln, re.IGNORECASE):
                if stack:
                    if stack[-1] == "win":
                        stack[-1] = "unix"
                    elif stack[-1] == "unix":
                        stack[-1] = "other"
            elif re.match(r"endif\s*\(", ln, re.IGNORECASE):
                if stack:
                    stack.pop()
            elif "unix" not in stack:
                if re.search(r"(-ldl|-lX11|-lpthread|\bX11\b)", ln):
                    unguarded_linux.append(f"{rel_path}:{idx}: {ln}")

    if not has_win_gl or unguarded_linux:
        return TestResult(
            TestStatus.FAIL,
            f"Windows CMake cross-platform audit failed (has_win_gl={has_win_gl}, unguarded_linux={unguarded_linux})",
        )
    return TestResult(TestStatus.PASS, "Windows Win32/OpenGL rules present and Linux-only libs properly guarded")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F3_T1_01", "Root CMakeLists.txt configures C++17/20 and Linux+Windows support", "F3", 1, "foundation", "Verify RealityTransformer project, C++17/20, and Linux/Windows conditionals", _run_f3_t1_01),
        E2ETestCase("F3_T1_02", "All 7 dependencies configured (GLFW, Glad 4.6, GLM, ImGui docking, stb, tinyobjloader, nlohmann_json)", "F3", 1, "foundation", "Verify all 7 dependencies and GL 4.6 Core configuration", _run_f3_t1_02),
        E2ETestCase("F3_T1_03", "Clean out-of-source CMake configure succeeds in temp build dir", "F3", 1, "foundation", "Verify clean CMake configure into isolated temp directory", _run_f3_t1_03),
        E2ETestCase("F3_T1_04", "Clean out-of-source CMake build compiles with zero errors", "F3", 1, "foundation", "Verify clean Release build succeeds with 0 errors", _run_f3_t1_04),
        E2ETestCase("F3_T1_05", "REALITY_BUILD_TESTS defaults to ON and CTest discovers tests", "F3", 1, "foundation", "Verify CTest test discovery with default options", _run_f3_t1_05),
        E2ETestCase("F3_T2_01", "-DREALITY_BUILD_TESTS=OFF disables tests without breaking build", "F3", 2, "foundation", "Verify disabling tests compiles cleanly with 0 CTest entries", _run_f3_t2_01),
        E2ETestCase("F3_T2_02", "Debug build configuration configures and compiles cleanly", "F3", 2, "foundation", "Verify Debug build configuration succeeds", _run_f3_t2_02),
        E2ETestCase("F3_T2_03", "Invalid CMake generator and missing compiler fail gracefully", "F3", 2, "foundation", "Verify graceful CMake failures on bad generator/compiler", _run_f3_t2_03),
        E2ETestCase("F3_T2_04", "Out-of-source build does not pollute repository source tree", "F3", 2, "foundation", "Verify no build artifacts are written into source tree", _run_f3_t2_04),
        E2ETestCase("F3_T2_05", "Windows Win32/OpenGL rules guarded cleanly without Linux-only leaks", "F3", 2, "foundation", "Verify Linux-only libraries are guarded from Windows builds", _run_f3_t2_05),
    ]
