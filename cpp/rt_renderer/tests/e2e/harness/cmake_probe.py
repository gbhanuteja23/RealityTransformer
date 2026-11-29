"""CMake cache & built-target discovery utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class BuildProbeResult:
    build_dir: Path | None
    configured: bool
    cmake_cache: dict[str, str] = field(default_factory=dict)
    generator: str | None = None
    binary_path: Path | None = None
    cpp_test_binaries: dict[str, Path] = field(default_factory=dict)
    built_targets: set[str] = field(default_factory=set)


def parse_cmake_cache(cache_path: Path) -> dict[str, str]:
    """Parse KEY:TYPE=VALUE entries from CMakeCache.txt."""
    result: dict[str, str] = {}
    if not cache_path.is_file():
        return result
    text = cache_path.read_text(encoding="utf-8", errors="replace")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        if "=" not in line:
            continue
        lhs, val = line.split("=", 1)
        key = lhs.split(":", 1)[0].strip()
        if key:
            result[key] = val.strip()
    return result


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def discover_engine_binary(build_dir: Path | None, override: Path | None = None) -> Path | None:
    """Locate the built RealityTransformer executable."""
    if override is not None:
        if _is_executable_file(override):
            return override.resolve()
        return None
    if build_dir is None or not build_dir.is_dir():
        return None
    candidates = [
        "RealityTransformer",
        "RealityTransformer.exe",
        "bin/RealityTransformer",
        "bin/RealityTransformer.exe",
        "src/RealityTransformer",
        "src/RealityTransformer.exe",
        "Debug/RealityTransformer",
        "Debug/RealityTransformer.exe",
        "Release/RealityTransformer",
        "Release/RealityTransformer.exe",
        "RelWithDebInfo/RealityTransformer",
        "RelWithDebInfo/RealityTransformer.exe",
    ]
    for rel in candidates:
        cand = build_dir / rel
        if _is_executable_file(cand):
            return cand.resolve()
    return None


def fetchcontent_reuse_args(build_dir: Path | None) -> list[str]:
    """Return per-dependency FetchContent source-dir & offline flags when build_dir/_deps is populated."""
    if build_dir is None:
        return []
    deps_dir = build_dir / "_deps"
    if not deps_dir.is_dir():
        return []
    src_dirs = sorted(
        (p for p in deps_dir.iterdir() if p.is_dir() and p.name.endswith("-src") and any(p.iterdir())),
        key=lambda p: p.name,
    )
    if not src_dirs:
        return []
    args: list[str] = []
    known_deps = {"glfw", "glm", "imgui", "tinyobjloader", "nlohmann_json"}
    found_deps: set[str] = set()
    for p in src_dirs:
        dep_name = p.name[: -len("-src")]
        found_deps.add(dep_name)
        upper_dep = dep_name.upper().replace("-", "_")
        args.append(f"-DFETCHCONTENT_SOURCE_DIR_{upper_dep}={p}")
    args.append("-DFETCHCONTENT_UPDATES_DISCONNECTED=ON")
    if known_deps.issubset(found_deps):
        args.append("-DFETCHCONTENT_FULLY_DISCONNECTED=ON")
    return args


def find_cpp_test_binary(build_dir: Path | None, target_name: str) -> Path | None:
    """Locate a built C++ E2E contract test binary inside build_dir."""
    if build_dir is None or not build_dir.is_dir():
        return None
    candidates = [
        build_dir / "tests" / "e2e" / target_name,
        build_dir / "tests" / "e2e" / f"{target_name}.exe",
        build_dir / "tests" / "e2e" / "suites" / "foundation" / target_name,
        build_dir / "tests" / "e2e" / "suites" / "foundation" / f"{target_name}.exe",
        build_dir / "tests" / "e2e" / "Debug" / target_name,
        build_dir / "tests" / "e2e" / "Release" / target_name,
        build_dir / "bin" / target_name,
        build_dir / target_name,
        build_dir / f"{target_name}.exe",
    ]
    for cand in candidates:
        if _is_executable_file(cand):
            return cand.resolve()
    return None


def probe_build(
    repo_root: Path,
    build_dir: Path | None = None,
    binary_override: Path | None = None,
) -> BuildProbeResult:
    """Inspect build_dir (or default repo_root/build) for CMake configuration and binaries."""
    resolved_build: Path | None = build_dir
    if resolved_build is None:
        env_build = os.environ.get("REALITY_BUILD_DIR")
        if env_build:
            resolved_build = Path(env_build)
        else:
            default_build = repo_root / "build"
            if default_build.is_dir():
                resolved_build = default_build

    if resolved_build is not None:
        resolved_build = resolved_build.resolve()

    cache_path = (resolved_build / "CMakeCache.txt") if resolved_build else None
    configured = bool(cache_path is not None and cache_path.is_file())
    cmake_cache = parse_cmake_cache(cache_path) if cache_path and configured else {}
    generator = cmake_cache.get("CMAKE_GENERATOR")

    binary_path = discover_engine_binary(resolved_build, binary_override)

    known_cpp_targets = [
        "foundation_core_test",
        "foundation_rhi_test",
        "foundation_layout_test",
    ]
    cpp_test_binaries: dict[str, Path] = {}
    built_targets: set[str] = set()

    if binary_path is not None:
        built_targets.add("RealityTransformer")

    for tgt in known_cpp_targets:
        found = find_cpp_test_binary(resolved_build, tgt)
        if found is not None:
            cpp_test_binaries[tgt] = found
            built_targets.add(tgt)

    if resolved_build is not None:
        e2e_bin_dir = resolved_build / "tests" / "e2e"
        if e2e_bin_dir.is_dir():
            for child in sorted(e2e_bin_dir.iterdir()):
                if _is_executable_file(child):
                    cpp_test_binaries.setdefault(child.stem, child.resolve())
                    built_targets.add(child.stem)

    return BuildProbeResult(
        build_dir=resolved_build,
        configured=configured,
        cmake_cache=cmake_cache,
        generator=generator,
        binary_path=binary_path,
        cpp_test_binaries=cpp_test_binaries,
        built_targets=built_targets,
    )
