"""Foundation Suite — Feature F1: Repo Audit & Migration Map (6 Tier 1 + 5 Tier 2)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from harness.e2e_api import E2ETestCase, PendingTargetError, TestContext, TestResult, TestStatus

LEGACY_PROJECTS = [f"OpenGLProj{i}" for i in range(1, 8)]
DISPOSITION_KEYWORDS = (
    "legacy_samples",
    "archive",
    "archived",
    "legacy",
    "reusable",
    "migrate",
    "migrated",
    "src/core",
    "src/rhi",
    "src/scene",
)


@dataclass
class MigrationValidationResult:
    valid: bool
    errors: list[str]
    warnings: list[str]
    headings: int
    non_empty_lines: int
    structured_entries: int


def _require_migration_map(ctx: TestContext) -> Path:
    map_path = ctx.repo_root / "docs" / "MIGRATION_MAP.md"
    if map_path.is_file():
        return map_path
    m1_started = (ctx.repo_root / "CMakeLists.txt").is_file() or (ctx.repo_root / "src").is_dir()
    if m1_started:
        # M1 has landed in repo, yet docs/MIGRATION_MAP.md is missing -> real failure
        raise AssertionError(f"M1 artifacts exist in repo but {map_path} is missing")
    raise PendingTargetError(f"M1 deliverable not present yet: {map_path}")


def _extract_project_lines(lines: list[str], proj: str) -> list[str]:
    pat = re.compile(rf"\b{re.escape(proj)}\b")
    matched: list[str] = []
    for idx, line in enumerate(lines):
        if pat.search(line):
            matched.append(line)
            # Include immediate indented bullet lines if section/bullet style is used
            if line.lstrip().startswith("#"):
                for j in range(idx + 1, min(idx + 8, len(lines))):
                    nxt = lines[j].strip()
                    if nxt.startswith("#"):
                        break
                    if nxt:
                        matched.append(nxt)
    return matched


def validate_migration_map(
    map_path: Path,
    repo_root: Path | None = None,
    check_m1_paths: bool = False,
) -> MigrationValidationResult:
    """Reusable strict validator for docs/MIGRATION_MAP.md completeness and format."""
    errors: list[str] = []
    warnings: list[str] = []

    if not map_path.is_file():
        return MigrationValidationResult(False, [f"File does not exist: {map_path}"], [], 0, 0, 0)

    raw_bytes = map_path.read_bytes()
    if len(raw_bytes) == 0:
        return MigrationValidationResult(False, ["File is empty (0 bytes)"], [], 0, 0, 0)
    if b"\x00" in raw_bytes:
        return MigrationValidationResult(False, ["Binary NUL bytes detected; invalid UTF-8 Markdown"], [], 0, 0, 0)

    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        return MigrationValidationResult(False, [f"Invalid UTF-8 encoding: {exc}"], [], 0, 0, 0)

    if len(raw_bytes) < 512:
        errors.append(f"File too small ({len(raw_bytes)} bytes < 512 bytes minimum)")

    lines = text.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    headings = [ln for ln in lines if re.match(r"^\s{0,3}#{1,6}\s+\S", ln)]

    if len(headings) < 2:
        errors.append(f"Expected >= 2 Markdown headings, found {len(headings)}")
    if len(non_empty) < 15:
        errors.append(f"Expected >= 15 non-empty lines, found {len(non_empty)}")

    # Fenced code blocks check
    fence_count = sum(1 for ln in lines if ln.strip().startswith("```"))
    if fence_count % 2 != 0:
        errors.append(f"Unbalanced Markdown fenced code blocks (count={fence_count})")

    # Markdown table consistency check
    structured_entries = 0
    in_fence = False
    table_cols: int | None = None
    seen_separator = False
    for idx, ln in enumerate(lines, start=1):
        stripped = ln.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            cols = len([c for c in stripped.split("|")[1:-1]])
            if table_cols is None:
                table_cols = cols
                seen_separator = False
                continue
            if cols != table_cols:
                errors.append(f"Malformed Markdown table column count at line {idx}: got {cols}, expected {table_cols}")
            if re.match(r"^\|[\s:\-\|]+\|$", stripped):
                seen_separator = True
            elif seen_separator:
                structured_entries += 1
        else:
            table_cols = None
            seen_separator = False
            if re.match(r"^[-*+]\s+\S", stripped) or re.match(r"^\d+\.\s+\S", stripped):
                structured_entries += 1

    if structured_entries < 7:
        errors.append(f"Expected >= 7 structured table/list entries, found {structured_entries}")

    # All 7 legacy projects present + classified (rejecting contradictory dispositions)
    negated_legacy_pat = re.compile(
        r"\b(?:keep at root|stay at root|remain at root|not\s+(?:in\s+)?legacy_samples|not\s+archived|do\s+not\s+archive)\b",
        re.IGNORECASE,
    )
    cleaned_for_global = negated_legacy_pat.sub(" ", text).lower()
    for proj in LEGACY_PROJECTS:
        proj_lines = _extract_project_lines(lines, proj)
        if not proj_lines:
            errors.append(f"Missing legacy project documentation: {proj}")
            continue
        joined = " ".join(proj_lines).lower()
        if negated_legacy_pat.search(joined):
            errors.append(f"Conflicting or unarchived disposition for legacy project {proj}")
            continue
        # Strip the project name itself before checking disposition tags
        cleaned = joined.replace(proj.lower(), "")
        if not any(kw in cleaned for kw in DISPOSITION_KEYWORDS):
            errors.append(f"Unclassified legacy project (missing reusable/archive/legacy disposition): {proj}")

    has_reusable = any(k in cleaned_for_global for k in ("reusable", "migrate", "src/core", "src/rhi", "src/scene"))
    has_legacy = any(k in cleaned_for_global for k in ("legacy_samples", "archive", "legacy"))
    if not has_reusable:
        errors.append("Missing reusable component classification section/column")
    if not has_legacy:
        errors.append("Missing legacy archive classification section/column")

    for marker in ("TODO", "TBD", "FIXME"):
        if re.search(rf"\b{marker}\b", text):
            errors.append(f"Unresolved placeholder marker '{marker}' found in migration map")

    if check_m1_paths and repo_root is not None:
        referenced_paths = set(re.findall(r"`((?:src|legacy_samples)/[A-Za-z0-9_./-]+|CMakeLists\.txt)`", text))
        for rel in sorted(referenced_paths):
            # Ignore M2-M5 planned subsystems explicitly marked on the same line as planned/M2..M5
            lines_with_rel = [ln for ln in lines if rel in ln]
            is_future_planned = all(
                re.search(r"\b(M[2-5]|planned|future)\b", ln, re.IGNORECASE) for ln in lines_with_rel
            )
            if is_future_planned:
                continue
            candidate = repo_root / rel.rstrip("/")
            if not candidate.exists():
                errors.append(f"Referenced M1 path does not exist in repo: {rel}")

    return MigrationValidationResult(
        valid=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        headings=len(headings),
        non_empty_lines=len(non_empty),
        structured_entries=structured_entries,
    )


def _run_f1_t1_01(ctx: TestContext) -> TestResult:
    try:
        map_path = _require_migration_map(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))

    raw = map_path.read_bytes()
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        return TestResult(TestStatus.FAIL, f"docs/MIGRATION_MAP.md is not valid UTF-8: {exc}")

    lines = text.splitlines()
    headings = [ln for ln in lines if re.match(r"^\s{0,3}#{1,6}\s+\S", ln)]
    non_empty = [ln for ln in lines if ln.strip()]
    if len(raw) < 512 or len(headings) < 2 or len(non_empty) < 15:
        return TestResult(
            TestStatus.FAIL,
            f"Migration map insufficient: size={len(raw)}B, headings={len(headings)}, lines={len(non_empty)}",
        )
    return TestResult(
        TestStatus.PASS,
        f"Valid Markdown migration map ({len(raw)} bytes, {len(headings)} headings, {len(non_empty)} lines)",
    )


def _run_f1_t1_02(ctx: TestContext) -> TestResult:
    try:
        map_path = _require_migration_map(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))
    text = map_path.read_text(encoding="utf-8", errors="replace")
    missing = [p for p in LEGACY_PROJECTS if not re.search(rf"\b{re.escape(p)}\b", text)]
    if missing:
        return TestResult(TestStatus.FAIL, f"Missing legacy project(s) in MIGRATION_MAP.md: {missing}")
    return TestResult(TestStatus.PASS, "All 7 legacy projects (OpenGLProj1..OpenGLProj7) documented")


def _run_f1_t1_03(ctx: TestContext) -> TestResult:
    try:
        map_path = _require_migration_map(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))
    lower = map_path.read_text(encoding="utf-8", errors="replace").lower()
    has_reusable = any(k in lower for k in ("reusable", "migrate", "src/core", "src/rhi", "src/scene"))
    has_legacy = any(k in lower for k in ("legacy_samples", "archive", "legacy"))
    if not (has_reusable and has_legacy):
        return TestResult(
            TestStatus.FAIL,
            f"Classification incomplete (reusable={has_reusable}, legacy={has_legacy})",
        )
    return TestResult(TestStatus.PASS, "Both reusable and legacy archive classifications present")


def _run_f1_t1_04(ctx: TestContext) -> TestResult:
    try:
        map_path = _require_migration_map(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))
    text = map_path.read_text(encoding="utf-8", errors="replace")
    families = {
        "ShaderClass": r"ShaderClass|Shader",
        "Camera": r"Camera",
        "VAO_VBO_EBO": r"VAO|VBO|EBO|VertexArray|Buffer",
        "Texture": r"Texture",
        "Mesh_Model": r"Mesh|Model",
        "Main_Window": r"Main\.cpp|Window|GLFW",
    }
    matched_families = [name for name, pat in families.items() if re.search(pat, text, re.IGNORECASE)]
    targets = [t for t in ("src/core", "src/rhi", "src/scene", "legacy_samples") if t in text]
    if len(matched_families) < 5 or len(targets) < 3:
        return TestResult(
            TestStatus.FAIL,
            f"Insufficient utility-to-module mapping: families={matched_families}, targets={targets}",
        )
    return TestResult(
        TestStatus.PASS,
        f"Mapped {len(matched_families)}/6 legacy component families across {targets}",
    )


def _run_f1_t1_05(ctx: TestContext) -> TestResult:
    try:
        map_path = _require_migration_map(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))
    lower = map_path.read_text(encoding="utf-8", errors="replace").lower()
    deps_found = [d for d in ("glfw", "glad", "glm", "stb") if d in lower]
    if "legacy_samples" not in lower or len(deps_found) < 3:
        return TestResult(
            TestStatus.FAIL,
            f"Missing archive destination or third-party dep audit (deps={deps_found})",
        )
    return TestResult(
        TestStatus.PASS,
        f"Archive destination 'legacy_samples' and dependencies {deps_found} documented",
    )


def _run_f1_t1_06(ctx: TestContext) -> TestResult:
    try:
        map_path = _require_migration_map(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))
    res = validate_migration_map(map_path)
    format_errors = [
        e for e in res.errors
        if ("table" in e.lower() or "fenced" in e.lower() or "structured" in e.lower())
    ]
    if format_errors or res.structured_entries < 7:
        return TestResult(TestStatus.FAIL, f"Markdown structure error(s): {format_errors or res.errors}")
    return TestResult(
        TestStatus.PASS,
        f"Markdown tables & fenced blocks parse cleanly ({res.structured_entries} structured entries)",
    )


def _run_f1_t2_01(ctx: TestContext) -> TestResult:
    try:
        map_path = _require_migration_map(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))
    tmp = ctx.make_temp_dir("f1_t2_01_")
    mutated = tmp / "MIGRATION_MAP_missing_p4.md"
    orig_lines = map_path.read_text(encoding="utf-8", errors="replace").splitlines()
    filtered = [ln for ln in orig_lines if "OpenGLProj4" not in ln]
    mutated.write_text("\n".join(filtered) + "\n", encoding="utf-8")

    res = validate_migration_map(mutated)
    if res.valid:
        return TestResult(TestStatus.FAIL, "Validator accepted migration map missing OpenGLProj4")
    if not any("OpenGLProj4" in e for e in res.errors):
        return TestResult(TestStatus.FAIL, f"Validator failed for wrong reason (did not name OpenGLProj4): {res.errors}")
    return TestResult(TestStatus.PASS, f"Validator accurately flagged missing OpenGLProj4: {res.errors[0]}")


def _run_f1_t2_02(ctx: TestContext) -> TestResult:
    try:
        _require_migration_map(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))
    tmp = ctx.make_temp_dir("f1_t2_02_")
    empty_f = tmp / "empty.md"
    corrupt_f = tmp / "corrupt.md"
    stub_f = tmp / "stub.md"

    empty_f.write_bytes(b"")
    corrupt_f.write_bytes(b"\x00\xff\xfe\x00MIGRATION\x80\x81")
    stub_f.write_text("# Migration Map\n", encoding="utf-8")

    for label, path in (("empty", empty_f), ("corrupt", corrupt_f), ("stub", stub_f)):
        res = validate_migration_map(path)
        if res.valid or not res.errors:
            return TestResult(TestStatus.FAIL, f"Validator failed to reject {label} file cleanly")

    return TestResult(TestStatus.PASS, "Validator cleanly rejected empty, binary-corrupt, and stub files")


def _run_f1_t2_03(ctx: TestContext) -> TestResult:
    try:
        map_path = _require_migration_map(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))
    tmp = ctx.make_temp_dir("f1_t2_03_")
    mutated = tmp / "MIGRATION_MAP_unclassified_p7.md"
    orig_lines = map_path.read_text(encoding="utf-8", errors="replace").splitlines()
    # Replace OpenGLProj7 lines with an unclassified entry lacking any disposition keyword
    out_lines = [ln for ln in orig_lines if "OpenGLProj7" not in ln]
    out_lines.append("- OpenGLProj7: pending classification")
    mutated.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    res = validate_migration_map(mutated)
    if res.valid:
        return TestResult(TestStatus.FAIL, "Validator silently accepted unclassified OpenGLProj7")
    if not any("OpenGLProj7" in e and "unclassified" in e.lower() for e in res.errors):
        return TestResult(TestStatus.FAIL, f"Expected unclassified OpenGLProj7 diagnostic, got: {res.errors}")
    return TestResult(TestStatus.PASS, f"Validator flagged unclassified OpenGLProj7: {res.errors[0]}")


def _run_f1_t2_04(ctx: TestContext) -> TestResult:
    try:
        map_path = _require_migration_map(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))
    if not ((ctx.repo_root / "src").is_dir() or (ctx.repo_root / "legacy_samples").is_dir()):
        raise PendingTargetError("Neither src/ nor legacy_samples/ exists yet to resolve M1 paths")

    res = validate_migration_map(map_path, repo_root=ctx.repo_root, check_m1_paths=True)
    path_errors = [e for e in res.errors if "does not exist" in e]
    if path_errors:
        return TestResult(TestStatus.FAIL, f"Broken M1 target paths in MIGRATION_MAP.md: {path_errors}")
    return TestResult(TestStatus.PASS, "All referenced M1 target paths resolve in repository")


def _run_f1_t2_05(ctx: TestContext) -> TestResult:
    try:
        map_path = _require_migration_map(ctx)
    except AssertionError as exc:
        return TestResult(TestStatus.FAIL, str(exc))
    text = map_path.read_text(encoding="utf-8", errors="replace")
    placeholders = [m for m in ("TODO", "TBD", "FIXME") if re.search(rf"\b{m}\b", text)]
    if placeholders:
        return TestResult(TestStatus.FAIL, f"Unresolved placeholder markers remain: {placeholders}")

    lines = text.splitlines()
    for proj in LEGACY_PROJECTS:
        p_lines = _extract_project_lines(lines, proj)
        if not p_lines:
            return TestResult(TestStatus.FAIL, f"Missing {proj} entry")
        joined = " ".join(p_lines).lower()
        # Check for conflicting keep-at-root / negated archive contradictions
        if re.search(
            r"\b(?:keep at root|stay at root|remain at root|not\s+(?:in\s+)?legacy_samples|not\s+archived|do\s+not\s+archive)\b",
            joined,
            re.IGNORECASE,
        ):
            return TestResult(TestStatus.FAIL, f"Conflicting disposition for {proj}")
    return TestResult(TestStatus.PASS, "Zero placeholders and zero conflicting dispositions across OpenGLProj1..7")


def collect_tests() -> list[E2ETestCase]:
    return [
        E2ETestCase("F1_T1_01", "Migration map exists and is non-empty Markdown", "F1", 1, "foundation", "Verify docs/MIGRATION_MAP.md exists and has valid Markdown content", _run_f1_t1_01),
        E2ETestCase("F1_T1_02", "All seven legacy lessons OpenGLProj1-7 documented", "F1", 1, "foundation", "Verify OpenGLProj1..7 are explicitly documented", _run_f1_t1_02),
        E2ETestCase("F1_T1_03", "Reusable vs legacy classification present", "F1", 1, "foundation", "Verify reusable vs legacy archive classifications exist", _run_f1_t1_03),
        E2ETestCase("F1_T1_04", "Reusable utilities mapped to target RealityTransformer modules", "F1", 1, "foundation", "Verify legacy utilities map to RealityTransformer subsystems", _run_f1_t1_04),
        E2ETestCase("F1_T1_05", "Third-party dependencies and archive destination documented", "F1", 1, "foundation", "Verify legacy_samples and third-party deps are documented", _run_f1_t1_05),
        E2ETestCase("F1_T1_06", "Structured Markdown tables/lists parse cleanly", "F1", 1, "foundation", "Verify Markdown table column consistency and balanced fences", _run_f1_t1_06),
        E2ETestCase("F1_T2_01", "Negative validator check: missing lesson detection", "F1", 2, "foundation", "Verify validator rejects map missing OpenGLProj4", _run_f1_t2_01),
        E2ETestCase("F1_T2_02", "Negative validator check: corrupt/truncated/empty file detection", "F1", 2, "foundation", "Verify validator rejects empty, NUL-corrupt, and stub files", _run_f1_t2_02),
        E2ETestCase("F1_T2_03", "Negative validator check: unclassified lesson detection", "F1", 2, "foundation", "Verify validator rejects unclassified OpenGLProj7", _run_f1_t2_03),
        E2ETestCase("F1_T2_04", "Referenced M1 target paths resolve cleanly", "F1", 2, "foundation", "Verify referenced M1 paths exist in repository", _run_f1_t2_04),
        E2ETestCase("F1_T2_05", "No duplicate conflicting dispositions or TODO placeholders", "F1", 2, "foundation", "Verify zero TODO/TBD/FIXME and no conflicting project dispositions", _run_f1_t2_05),
    ]
