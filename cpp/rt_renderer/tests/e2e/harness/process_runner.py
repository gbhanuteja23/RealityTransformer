"""Subprocess, Xvfb, and Mesa OpenGL 4.6 environment utilities."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALID_GL_BACKENDS = ("auto", "llvmpipe", "d3d12-nvidia", "native")


@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool
    command: list[str]
    terminated_by_signal: int | None = None


def resolve_gl_backend(gl_backend: str = "auto", force_software: bool = False) -> str:
    if force_software:
        return "llvmpipe"
    backend = gl_backend.lower().strip()
    if backend == "auto":
        env_backend = os.environ.get("RT_E2E_GL_BACKEND", "llvmpipe").lower().strip()
        return env_backend if env_backend in VALID_GL_BACKENDS and env_backend != "auto" else "llvmpipe"
    if backend not in VALID_GL_BACKENDS:
        return "llvmpipe"
    return backend


def build_gl_env(
    base_env: dict[str, str] | None = None,
    gl_backend: str = "auto",
    force_software: bool = False,
) -> dict[str, str]:
    """Build environment variables enabling OpenGL 4.6 Core on Mesa/WSL2."""
    env = dict(os.environ if base_env is None else base_env)
    backend = resolve_gl_backend(gl_backend, force_software=force_software)

    if backend == "llvmpipe":
        env["MESA_GL_VERSION_OVERRIDE"] = "4.6"
        env["MESA_GLSL_VERSION_OVERRIDE"] = "460"
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
        env.pop("MESA_D3D12_DEFAULT_ADAPTER_NAME", None)
    elif backend == "d3d12-nvidia":
        env["MESA_GL_VERSION_OVERRIDE"] = "4.6"
        env["MESA_GLSL_VERSION_OVERRIDE"] = "460"
        env["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
        env.pop("LIBGL_ALWAYS_SOFTWARE", None)
    elif backend == "native":
        # Pure passthrough without Mesa version overrides.
        pass

    return env


def run_command(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_s: float = 60.0,
) -> RunResult:
    """Run a command with explicit timeout handling and signal decoding."""
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            errors="replace",
        )
        duration = round(time.monotonic() - t0, 6)
        sig = -proc.returncode if proc.returncode < 0 else None
        if sig is None and proc.returncode >= 128:
            possible = proc.returncode - 128
            if possible in (signal.SIGSEGV.value, signal.SIGABRT.value, signal.SIGILL.value, signal.SIGFPE.value):
                sig = possible
        return RunResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            duration_s=duration,
            timed_out=False,
            command=list(cmd),
            terminated_by_signal=sig,
        )
    except subprocess.TimeoutExpired as exc:
        duration = round(time.monotonic() - t0, 6)
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return RunResult(
            returncode=124,
            stdout=stdout,
            stderr=stderr,
            duration_s=duration,
            timed_out=True,
            command=list(cmd),
            terminated_by_signal=None,
        )


def _wrap_xvfb_cmd(cmd: list[str], screen: str = "1280x720x24") -> list[str]:
    xvfb = shutil.which("xvfb-run")
    if not xvfb:
        return list(cmd)
    return [xvfb, "-a", "-s", f"-screen 0 {screen}", *cmd]


def run_engine_cli(
    binary: Path,
    args: list[str],
    cwd: Path | None = None,
    timeout_s: float = 60.0,
    use_xvfb: bool | None = None,
    gl_backend: str = "auto",
    force_software: bool = False,
    extra_env: dict[str, str] | None = None,
) -> RunResult:
    """Invoke RealityTransformer or C++ E2E binary in CLI mode."""
    env = build_gl_env(gl_backend=gl_backend, force_software=force_software)
    if extra_env:
        env.update(extra_env)

    cmd = [str(binary), *args]
    should_xvfb = False
    if use_xvfb is True:
        should_xvfb = shutil.which("xvfb-run") is not None
    elif use_xvfb is None:
        if not env.get("DISPLAY") and shutil.which("xvfb-run") is not None:
            should_xvfb = True

    if should_xvfb:
        cmd = _wrap_xvfb_cmd(cmd)

    return run_command(cmd, cwd=cwd, env=env, timeout_s=timeout_s)


def run_engine_xvfb(
    binary: Path,
    args: list[str],
    cwd: Path | None = None,
    timeout_s: float = 60.0,
    gl_backend: str = "auto",
    force_software: bool = False,
    extra_env: dict[str, str] | None = None,
) -> RunResult:
    """Invoke binary isolated inside Xvfb (-screen 0 1280x720x24) with GL 4.6 env."""
    return run_engine_cli(
        binary=binary,
        args=args,
        cwd=cwd,
        timeout_s=timeout_s,
        use_xvfb=True,
        gl_backend=gl_backend,
        force_software=force_software,
        extra_env=extra_env,
    )


def run_interactive_sigterm(
    binary: Path,
    args: list[str],
    wait_before_term_s: float = 1.5,
    term_timeout_s: float = 5.0,
    cwd: Path | None = None,
    use_xvfb: bool = True,
    gl_backend: str = "auto",
) -> RunResult:
    """Launch an interactive session, allow warm-up, then send SIGTERM cleanly."""
    env = build_gl_env(gl_backend=gl_backend)
    cmd = [str(binary), *args]
    if use_xvfb and shutil.which("xvfb-run"):
        cmd = _wrap_xvfb_cmd(cmd)

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        errors="replace",
    )

    try:
        time.sleep(wait_before_term_s)
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=term_timeout_s)
        duration = round(time.monotonic() - t0, 6)
        rc = proc.returncode
        sig = -rc if rc < 0 else None
        return RunResult(
            returncode=rc,
            stdout=stdout,
            stderr=stderr,
            duration_s=duration,
            timed_out=False,
            command=cmd,
            terminated_by_signal=sig,
        )
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
        duration = round(time.monotonic() - t0, 6)
        return RunResult(
            returncode=124,
            stdout=stdout,
            stderr=stderr,
            duration_s=duration,
            timed_out=True,
            command=cmd,
            terminated_by_signal=None,
        )


def probe_gl_environment(gl_backend: str = "auto") -> dict[str, Any]:
    """Probe host Xvfb and OpenGL 4.6 capabilities without requiring external packages."""
    xvfb_path = shutil.which("xvfb-run")
    glxinfo_path = shutil.which("glxinfo")
    resolved_backend = resolve_gl_backend(gl_backend)
    info: dict[str, Any] = {
        "gl_backend": resolved_backend,
        "xvfb_available": xvfb_path is not None,
        "glxinfo_available": glxinfo_path is not None,
        "display": os.environ.get("DISPLAY"),
        "gl46_capable": False,
        "renderer": None,
        "gl_version": None,
        "glsl_version": None,
    }
    if not glxinfo_path:
        return info

    env = build_gl_env(gl_backend=resolved_backend)
    cmd = [glxinfo_path, "-B"]
    if xvfb_path is not None:
        cmd = _wrap_xvfb_cmd(cmd)
    elif not env.get("DISPLAY"):
        return info

    res = run_command(cmd, env=env, timeout_s=15.0)
    if res.returncode != 0:
        info["probe_error"] = (res.stderr or res.stdout).strip()[:400]
        return info

    out = res.stdout
    for line in out.splitlines():
        if "OpenGL renderer string:" in line:
            info["renderer"] = line.split(":", 1)[1].strip()
        elif "OpenGL core profile version string:" in line:
            info["gl_version"] = line.split(":", 1)[1].strip()
        elif "OpenGL core profile shading language version string:" in line:
            info["glsl_version"] = line.split(":", 1)[1].strip()

    ver = info.get("gl_version") or ""
    m = re.search(r"(\d+)\.(\d+)", ver)
    if m:
        major, minor = int(m.group(1)), int(m.group(2))
        info["gl46_capable"] = (major > 4) or (major == 4 and minor >= 6)
    return info
