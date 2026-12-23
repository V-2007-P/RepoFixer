"""Adaptive validation strategy selection, static doc validation, and safe unified-diff splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
import subprocess

from pydantic import BaseModel, ConfigDict

from app.agents.models import CandidatePatch, FixPlan, IssueAnalysis
from app.agents.patch_validator import (
    _DIFF,
    _HUNK,
    _SENSITIVE,
    is_approved_new_test_path,
    normalize_patch_path,
    validate_patch,
)
from app.execution.dependencies import ParsedDependencyManifest
from app.execution.models import (
    DockerExecutionConfig,
    FrameworkDetectionResult,
    ValidationStrategy,
)
from app.ingestion.compatibility import CompatibilityReport

_DOC_EXTENSIONS = frozenset({".md", ".markdown", ".rst", ".txt"})
_DOC_BASENAMES = frozenset({"readme", "readme.md", "readme.rst", "readme.txt", "changelog.md", "contributing.md"})
_MD_LINK_RE = re.compile(r"!?(?:\[[^\]]*\])\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_STDLIB_IMAGE_PREFIXES = ("python:", "docker.io/library/python:")
_REFACTOR_KEYWORDS = ("refactor", "rename", "cleanup", "clean up", "extract helper", "simplify", "reorganize")
_BEHAVIOR_KEYWORDS = (
    "bug",
    "fix",
    "error",
    "exception",
    "validate",
    "validation",
    "invalid",
    "crash",
    "fail",
    "edge case",
    "add ",
    "implement",
    "feature",
)


def _is_doc_path(path: str) -> bool:
    norm = normalize_patch_path(path)
    pure = PurePosixPath(norm)
    lower_name = pure.name.lower()
    if lower_name in _DOC_BASENAMES:
        return True
    if pure.suffix.lower() in _DOC_EXTENSIONS and not lower_name.startswith("requirements"):
        return True
    return False


class SplitPatchResult(BaseModel):
    """Exact separation of production hunks and generated test hunks."""

    model_config = ConfigDict(frozen=True)

    production_diff: str
    generated_test_diff: str
    production_paths: tuple[str, ...] = ()
    test_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class _ParsedFileSection:
    path: str
    is_test: bool
    raw_lines: tuple[str, ...]
    hunk_lines: tuple[str, ...]


def _parse_diff_sections(unified_diff: str) -> list[_ParsedFileSection]:
    if not unified_diff or not unified_diff.strip():
        raise ValueError("Patch diff cannot be empty.")
    if not unified_diff.endswith("\n"):
        raise ValueError("Patch diff must end with a newline.")

    lines = unified_diff.splitlines(keepends=True)
    sections: list[_ParsedFileSection] = []
    seen_paths: set[str] = set()
    idx = 0

    while idx < len(lines):
        line = lines[idx]
        m = _DIFF.match(line.rstrip("\r\n"))
        if not m:
            raise ValueError(f"Expected 'diff --git' header at line {idx + 1}.")
        raw_a, raw_b = m.group(1), m.group(2)
        if "\\" in raw_a or "\\" in raw_b or "\x00" in raw_a or "\x00" in raw_b:
            raise ValueError("Patch path contains unsafe backslash or NUL byte.")
        pure_a = PurePosixPath(raw_a)
        pure_b = PurePosixPath(raw_b)
        if pure_a.is_absolute() or pure_b.is_absolute() or ".." in pure_a.parts or ".." in pure_b.parts:
            raise ValueError("Path traversal or absolute path is forbidden in patch.")
        norm_a = normalize_patch_path(raw_a)
        norm_b = normalize_patch_path(raw_b)
        if norm_a != norm_b:
            raise ValueError(f"Rename or mismatched diff paths are not supported: {norm_a} -> {norm_b}")
        if norm_b in seen_paths:
            raise ValueError(f"Duplicate file section for '{norm_b}'.")
        if PurePosixPath(norm_b).name.lower() in _SENSITIVE or ".git" in {p.lower() for p in PurePosixPath(norm_b).parts}:
            raise ValueError(f"Sensitive or prohibited path '{norm_b}' in patch.")
        seen_paths.add(norm_b)

        sec_start = idx
        idx += 1
        saw_minus = False
        saw_plus = False
        saw_hunk = False
        hunk_payload: list[str] = []

        while idx < len(lines) and not lines[idx].startswith("diff --git "):
            cur = lines[idx]
            stripped = cur.rstrip("\r\n")
            if stripped.startswith("GIT binary patch") or stripped.startswith("Binary files "):
                raise ValueError(f"Binary diff is forbidden for '{norm_b}'.")
            if stripped.startswith(("rename from ", "rename to ", "copy from ", "copy to ", "deleted file mode ")):
                raise ValueError(f"Unsupported git file operation '{stripped}' for '{norm_b}'.")
            if stripped.startswith("new file mode ") and stripped != "new file mode 100644":
                raise ValueError(f"Unsupported new file mode '{stripped}' for '{norm_b}'.")
            if stripped.startswith("--- "):
                if stripped != "--- /dev/null" and stripped != f"--- a/{raw_a}":
                    raise ValueError(f"Invalid '---' header for '{norm_b}'.")
                saw_minus = True
                idx += 1
                continue
            if stripped.startswith("+++ "):
                if stripped == "+++ /dev/null" or stripped != f"+++ b/{raw_b}":
                    raise ValueError(f"Invalid or deleting '+++' header for '{norm_b}'.")
                saw_plus = True
                idx += 1
                continue
            if stripped.startswith("@@ "):
                hm = _HUNK.match(stripped)
                if not hm:
                    raise ValueError(f"Malformed hunk header '{stripped}' for '{norm_b}'.")
                old_count = int(hm.group("old_count") or "1")
                new_count = int(hm.group("new_count") or "1")
                saw_hunk = True
                idx += 1
                old_seen = 0
                new_seen = 0
                while idx < len(lines) and not lines[idx].startswith("diff --git ") and not lines[idx].startswith("@@ "):
                    hline = lines[idx]
                    hstripped = hline.rstrip("\r\n")
                    if hstripped == r"\ No newline at end of file":
                        hunk_payload.append(hline)
                        idx += 1
                        continue
                    if not hstripped:
                        raise ValueError(f"Invalid unprefixed blank line inside hunk for '{norm_b}'.")
                    prefix = hstripped[0]
                    if prefix == " ":
                        old_seen += 1
                        new_seen += 1
                    elif prefix == "-":
                        old_seen += 1
                    elif prefix == "+":
                        new_seen += 1
                    else:
                        raise ValueError(f"Invalid hunk line prefix '{prefix}' for '{norm_b}'.")
                    hunk_payload.append(hline)
                    idx += 1
                if old_seen != old_count or new_seen != new_count:
                    raise ValueError(
                        f"Hunk line count mismatch for '{norm_b}': expected -{old_count}/+{new_count}, got -{old_seen}/+{new_seen}."
                    )
                continue
            idx += 1

        if not (saw_minus and saw_plus and saw_hunk):
            raise ValueError(f"Incomplete diff section for '{norm_b}'.")

        sections.append(
            _ParsedFileSection(
                path=norm_b,
                is_test=is_approved_new_test_path(norm_b),
                raw_lines=tuple(lines[sec_start:idx]),
                hunk_lines=tuple(hunk_payload),
            )
        )

    return sections


def split_candidate_patch(unified_diff: str) -> SplitPatchResult:
    """Safely split a unified diff into production_diff and generated_test_diff."""
    sections = _parse_diff_sections(unified_diff)
    all_paths = {s.path for s in sections}
    allowed_new_tests = {s.path for s in sections if s.is_test}
    allowed_new_sources = {s.path for s in sections if not s.is_test and s.path.endswith(".py")}
    validation = validate_patch(
        unified_diff,
        all_paths,
        allowed_new_test_paths=allowed_new_tests,
        allowed_new_source_paths=allowed_new_sources,
    )
    if not validation.valid:
        raise ValueError("; ".join(validation.errors))

    prod_sections = [s for s in sections if not s.is_test]
    test_sections = [s for s in sections if s.is_test]

    prod_diff = "".join("".join(s.raw_lines) for s in prod_sections)
    test_diff = "".join("".join(s.raw_lines) for s in test_sections)

    # Verify exact preservation of all sections and hunks without silent drops.
    reconstructed_sections = _parse_diff_sections(prod_diff + test_diff)
    orig_map = {s.path: s.hunk_lines for s in sections}
    recon_map = {s.path: s.hunk_lines for s in reconstructed_sections}
    if orig_map != recon_map:
        raise ValueError("Split patch verification failed: reconstructed hunks differ from original diff.")

    return SplitPatchResult(
        production_diff=prod_diff,
        generated_test_diff=test_diff,
        production_paths=tuple(s.path for s in prod_sections),
        test_paths=tuple(s.path for s in test_sections),
    )


class StaticDocValidationResult(BaseModel):
    """Outcome of static validation for documentation-only patches."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    changed_paths: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class StaticDocValidator:
    """Validates documentation-only patches without executing untrusted repo code."""

    def validate(self, workspace_path: Path, unified_diff: str) -> StaticDocValidationResult:
        errors: list[str] = []
        warnings: list[str] = []
        try:
            sections = _parse_diff_sections(unified_diff)
        except ValueError as error:
            return StaticDocValidationResult(valid=False, errors=(str(error),))

        changed_paths = tuple(s.path for s in sections)
        for sec in sections:
            if not _is_doc_path(sec.path):
                errors.append(f"Non-documentation path '{sec.path}' is forbidden in a doc-only patch.")

        if errors:
            return StaticDocValidationResult(valid=False, changed_paths=changed_paths, errors=tuple(errors))

        # Check git apply --check --whitespace=error when workspace is a git repo.
        root = workspace_path.resolve()
        if (root / ".git").exists():
            check = subprocess.run(
                ["git", "-C", str(root), "apply", "--check", "--whitespace=error", "-"],
                input=unified_diff,
                text=True,
                capture_output=True,
            )
            if check.returncode != 0:
                from app.execution.patch_applier import GitPatchApplier

                realigned_bytes, _ = GitPatchApplier._realign_hunk_headers_for_workspace(root, unified_diff)
                if realigned_bytes is not None:
                    recheck = subprocess.run(
                        ["git", "-C", str(root), "apply", "--check", "--whitespace=error", "-"],
                        input=realigned_bytes,
                        text=False,
                        capture_output=True,
                    )
                    if recheck.returncode == 0:
                        check = subprocess.CompletedProcess(recheck.args, 0, b"", b"")
                if check.returncode != 0:
                    msg = (check.stderr or check.stdout or "git apply --check failed").strip()
                    errors.append(f"git diff/apply check failed: {msg}")

        # Check Markdown fence balance and relative link targets on post-patch content.
        for sec in sections:
            if PurePosixPath(sec.path).suffix.lower() not in {".md", ".markdown"}:
                continue
            target = (root / sec.path).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                errors.append(f"Documentation path '{sec.path}' escapes workspace root.")
                continue
            original_text = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
            try:
                patched_text = self._apply_section_hunks(original_text, sec.raw_lines)
            except Exception as error:
                errors.append(f"Failed to reconstruct patched Markdown '{sec.path}': {error}")
                continue

            if not self._fences_balanced(patched_text):
                errors.append(f"Unbalanced Markdown code fences in '{sec.path}'.")

            for link in _MD_LINK_RE.findall(patched_text):
                clean = link.split("#", 1)[0].strip()
                if not clean or "://" in clean or clean.startswith(("mailto:", "#")):
                    continue
                if clean.startswith("/") or "\\" in clean or "\x00" in clean:
                    errors.append(f"Invalid local link target '{link}' in '{sec.path}'.")
                    continue
                resolved_link = (target.parent / clean).resolve()
                try:
                    resolved_link.relative_to(root)
                except ValueError:
                    errors.append(f"Markdown link '{link}' in '{sec.path}' traverses outside repository.")
                    continue
                if not resolved_link.exists():
                    errors.append(f"Broken internal Markdown reference '{link}' in '{sec.path}'.")

        return StaticDocValidationResult(
            valid=not errors,
            changed_paths=changed_paths,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    @staticmethod
    def _apply_section_hunks(original_text: str, raw_lines: tuple[str, ...]) -> str:
        is_new_file = any(line.rstrip("\r\n") == "--- /dev/null" for line in raw_lines)
        if is_new_file:
            added: list[str] = []
            in_hunk = False
            for line in raw_lines:
                stripped = line.rstrip("\r\n")
                if stripped.startswith("@@ "):
                    in_hunk = True
                    continue
                if in_hunk and stripped.startswith("+"):
                    added.append(line[1:])
            return "".join(added)

        orig_lines = original_text.splitlines(keepends=True)
        orig_stripped = [ln.rstrip("\r\n") for ln in orig_lines]
        out: list[str] = []
        cursor = 0
        idx = 0
        while idx < len(raw_lines):
            stripped = raw_lines[idx].rstrip("\r\n")
            hm = _HUNK.match(stripped)
            if not hm:
                idx += 1
                continue
            old_start = int(hm.group("old_start"))
            preferred = max(0, old_start - 1)
            idx += 1

            hunk_body: list[str] = []
            while idx < len(raw_lines) and not raw_lines[idx].startswith("@@ "):
                hunk_body.append(raw_lines[idx])
                idx += 1

            old_expected: list[str] = []
            for hline in hunk_body:
                hstripped = hline.rstrip("\r\n")
                if hstripped == r"\ No newline at end of file":
                    continue
                if hstripped.startswith((" ", "-")):
                    old_expected.append(hstripped[1:])

            n_old = len(old_expected)
            if preferred < cursor:
                raise ValueError(f"Hunk start {old_start} overlaps previous hunk at {cursor}")
            if (
                preferred + n_old <= len(orig_stripped)
                and orig_stripped[preferred : preferred + n_old] == old_expected
            ):
                start_idx = preferred
            elif n_old > 0:
                matches = [
                    pos
                    for pos in range(cursor, len(orig_stripped) - n_old + 1)
                    if orig_stripped[pos : pos + n_old] == old_expected
                ]
                if not matches:
                    raise ValueError("Context line mismatch while reconstructing Markdown")
                if len(matches) > 1:
                    raise ValueError("Ambiguous hunk context while reconstructing Markdown")
                start_idx = matches[0]
            else:
                if preferred > len(orig_lines):
                    raise ValueError(f"Hunk start {old_start} out of bounds for {len(orig_lines)} lines")
                start_idx = preferred

            out.extend(orig_lines[cursor:start_idx])
            cursor = start_idx
            for hline in hunk_body:
                hstripped = hline.rstrip("\r\n")
                if hstripped == r"\ No newline at end of file":
                    continue
                prefix = hline[0]
                content = hline[1:]
                if prefix == " ":
                    if cursor >= len(orig_lines) or orig_stripped[cursor] != hstripped[1:]:
                        raise ValueError("Context line mismatch while reconstructing Markdown")
                    out.append(orig_lines[cursor])
                    cursor += 1
                elif prefix == "-":
                    if cursor >= len(orig_lines) or orig_stripped[cursor] != hstripped[1:]:
                        raise ValueError("Deleted line mismatch while reconstructing Markdown")
                    cursor += 1
                elif prefix == "+":
                    out.append(content)
        out.extend(orig_lines[cursor:])
        return "".join(out)

    @staticmethod
    def _fences_balanced(text: str) -> bool:
        open_char: str | None = None
        open_len = 0
        for line in text.splitlines():
            m = _FENCE_RE.match(line)
            if not m:
                continue
            marker = m.group(1)
            ch = marker[0]
            if open_char is None:
                open_char = ch
                open_len = len(marker)
            elif ch == open_char and len(marker) >= open_len and line.strip() == marker:
                open_char = None
                open_len = 0
        return open_char is None


class AdaptiveValidationSelector:
    """Selects a validation strategy from issue analysis, fix plan, patch, and repo state."""

    def select(
        self,
        *,
        issue_analysis: IssueAnalysis,
        plan: FixPlan | None = None,
        patch: CandidatePatch | None = None,
        compatibility: CompatibilityReport | None = None,
        changed_paths: tuple[str, ...] = (),
        framework: FrameworkDetectionResult | None = None,
        parsed_dependencies: ParsedDependencyManifest | None = None,
        docker_config: DockerExecutionConfig | None = None,
    ) -> ValidationStrategy:
        effective_paths = tuple(
            dict.fromkeys(
                [
                    *(normalize_patch_path(p) for p in changed_paths if p),
                    *((normalize_patch_path(c.path) for c in plan.changes) if plan is not None else ()),
                ]
            )
        )
        has_existing_tests = bool(framework is not None and framework.supported)
        missing_deps = self._detect_missing_dependencies(
            framework=framework,
            parsed_dependencies=parsed_dependencies,
            docker_config=docker_config,
        )

        # D. Documentation-only changes
        if effective_paths and all(_is_doc_path(p) for p in effective_paths):
            return ValidationStrategy(
                strategy="doc_static_validation",
                run_existing_tests=has_existing_tests and not missing_deps,
                requires_targeted_test_generation=False,
                require_base_failure=False,
                missing_test_dependencies=missing_deps,
                preferred_test_runner=framework.framework if has_existing_tests and not missing_deps else "none",
                rationale="All changed paths are documentation files; use static doc validation.",
            )

        # Detect whether patch or plan already includes a targeted test in tests/
        has_targeted_test = False
        if patch is not None and patch.unified_diff.strip():
            try:
                split = split_candidate_patch(patch.unified_diff)
                has_targeted_test = bool(split.test_paths)
            except ValueError:
                has_targeted_test = any(is_approved_new_test_path(p) for p in effective_paths)
        elif plan is not None:
            has_targeted_test = any(
                c.change_type == "create_test" or is_approved_new_test_path(normalize_patch_path(c.path))
                for c in plan.changes
            )

        preferred_runner: str = "unittest"
        if framework is not None and framework.supported and framework.framework == "pytest" and "pytest" not in missing_deps:
            preferred_runner = "pytest"

        # C. Refactoring: run existing tests + compile checks; do NOT require base commit failure.
        if self._is_refactoring(issue_analysis, plan):
            if has_existing_tests:
                return ValidationStrategy(
                    strategy="existing_tests",
                    run_existing_tests=True,
                    requires_targeted_test_generation=False,
                    require_base_failure=False,
                    missing_test_dependencies=missing_deps,
                    preferred_test_runner=framework.framework,  # type: ignore[arg-type]
                    rationale="Refactoring preserves existing behavior; run existing tests without requiring base failure.",
                )
            return ValidationStrategy(
                strategy="python_compile_smoke",
                run_existing_tests=False,
                requires_targeted_test_generation=False,
                require_base_failure=False,
                missing_test_dependencies=missing_deps,
                preferred_test_runner="none",
                rationale="Refactoring in repository without existing tests; run Python compile smoke validation.",
            )

        # A & B. Behavior-changing Python code (bug fix, new function/module, validation, error handling)
        # Never infer existing tests cover the changed behavior merely because tests exist.
        return ValidationStrategy(
            strategy="differential_regression",
            run_existing_tests=has_existing_tests,
            requires_targeted_test_generation=not has_targeted_test,
            require_base_failure=True,
            missing_test_dependencies=missing_deps,
            preferred_test_runner=preferred_runner,  # type: ignore[arg-type]
            rationale=(
                "Behavior-changing Python fix requires differential regression verification "
                "(existing suite does not guarantee coverage of the modified behavior)."
            ),
        )

    @staticmethod
    def _is_refactoring(issue_analysis: IssueAnalysis, plan: FixPlan | None) -> bool:
        cat = issue_analysis.category.lower()
        text = " ".join(
            [
                cat,
                issue_analysis.summary.lower(),
                plan.proposed_change.lower() if plan is not None else "",
            ]
        )
        if "refactor" in cat:
            return True
        has_refactor = any(kw in text for kw in _REFACTOR_KEYWORDS)
        has_behavior = any(kw in text for kw in _BEHAVIOR_KEYWORDS)
        return has_refactor and not has_behavior

    @staticmethod
    def _detect_missing_dependencies(
        *,
        framework: FrameworkDetectionResult | None,
        parsed_dependencies: ParsedDependencyManifest | None,
        docker_config: DockerExecutionConfig | None,
    ) -> tuple[str, ...]:
        missing: list[str] = []
        cfg = docker_config or DockerExecutionConfig()
        has_env = cfg.provisioned_env_path is not None or cfg.trusted_wheelhouse_path is not None
        is_custom_pytest_only = (
            parsed_dependencies is not None
            and parsed_dependencies.inferred_dependencies_used
            and not parsed_dependencies.runtime_deps
            and [d.normalized_name for d in parsed_dependencies.test_deps] == ["pytest"]
            and not any(cfg.image.startswith(p) for p in _STDLIB_IMAGE_PREFIXES)
        )
        if parsed_dependencies is not None and parsed_dependencies.has_external_dependencies and not has_env and not is_custom_pytest_only:
            missing.extend(parsed_dependencies.resolved_requirements)
        if framework is not None and framework.requires_pytest and not has_env:
            if any(cfg.image.startswith(p) for p in _STDLIB_IMAGE_PREFIXES) and "pytest" not in missing:
                missing.append("pytest")
        return tuple(dict.fromkeys(missing))
