"""Core E2E API types, status semantics, and test context helpers."""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable


class TestStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    PENDING_TARGET = "PENDING_TARGET"


class PendingTargetError(RuntimeError):
    """Raised when an upstream build target, binary, or file is not yet available."""


@dataclass
class TestResult:
    status: TestStatus
    message: str
    duration_s: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class TestContext:
    repo_root: Path
    build_dir: Path | None
    binary_path: Path | None
    probe: Any
    gl_env: dict[str, Any]
    artifacts_dir: Path
    gl_backend: str = "auto"

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.repo_root / p)

    def require_file(self, rel_or_abs: str | Path, reason: str = "") -> Path:
        target = self.resolve_path(rel_or_abs)
        if not target.is_file():
            suffix = f" ({reason})" if reason else ""
            raise PendingTargetError(f"Required file not present: {target}{suffix}")
        return target

    def require_dir(self, rel_or_abs: str | Path, reason: str = "") -> Path:
        target = self.resolve_path(rel_or_abs)
        if not target.is_dir():
            suffix = f" ({reason})" if reason else ""
            raise PendingTargetError(f"Required directory not present: {target}{suffix}")
        return target

    def require_binary(self) -> Path:
        if self.binary_path is not None and self.binary_path.is_file():
            return self.binary_path
        raise PendingTargetError(
            "RealityTransformer executable not found; build target has not landed or --build-dir/--binary not built."
        )

    def require_cpp_target(self, target_name: str) -> Path:
        if self.probe is not None:
            found = self.probe.cpp_test_binaries.get(target_name)
            if found is not None and Path(found).is_file():
                return Path(found)
        from .cmake_probe import find_cpp_test_binary

        found = find_cpp_test_binary(self.build_dir, target_name)
        if found is not None and found.is_file():
            return found
        raise PendingTargetError(
            f"C++ E2E target '{target_name}' is not built (guarded by upstream CMake library target)."
        )

    def make_temp_dir(self, prefix: str = "rt_e2e_") -> Path:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=prefix, dir=str(self.artifacts_dir)))


@dataclass
class E2ETestCase:
    id: str
    name: str
    feature: str
    tier: int
    suite: str
    description: str
    run_fn: Callable[[TestContext], TestResult]
    features: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.feature = self.feature.upper()
        if not self.features:
            self.features = (self.feature,)
        else:
            self.features = tuple(f.upper() for f in self.features)

    def run(self, ctx: TestContext) -> TestResult:
        t0 = time.monotonic()
        try:
            res = self.run_fn(ctx)
        except PendingTargetError as exc:
            res = TestResult(TestStatus.PENDING_TARGET, str(exc))
        except Exception as exc:  # noqa: BLE001
            res = TestResult(TestStatus.FAIL, f"Unhandled test exception: {type(exc).__name__}: {exc}")
        elapsed = time.monotonic() - t0
        if res.duration_s == 0.0:
            res.duration_s = round(elapsed, 6)
        return res


def evaluate_exit_code(results: list[TestResult], strict: bool = False) -> int:
    """Pure exit-code evaluator enforcing strict PENDING_TARGET non-masking."""
    has_fail = any(r.status == TestStatus.FAIL for r in results)
    if has_fail:
        return 1
    if strict and any(r.status == TestStatus.PENDING_TARGET for r in results):
        return 1
    return 0
