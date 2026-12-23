"""Safe, non-mutating-on-origin Git patch application inside isolated workspaces."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Protocol

from app.agents.models import CandidatePatch
from app.agents.patch_validator import is_approved_new_source_path, is_approved_new_test_path, normalize_patch_path, validate_patch
from app.execution.models import ExecutionWorkspace, PatchApplicationResult
from app.execution.strategy import _parse_diff_sections

_HUNK_HEADER_RE = re.compile(r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? \+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@")


class PatchApplier(Protocol):
    """Boundary for applying a validated patch inside an isolated workspace."""

    def apply(
        self,
        workspace: ExecutionWorkspace,
        patch: CandidatePatch,
        allowed_paths: set[str],
    ) -> PatchApplicationResult:
        """Validate and apply patch inside workspace; never modify other directories."""


class GitPatchApplier:
    """Revalidates diffs, blocks symlink escapes, and applies via git apply --check + apply."""

    _safe_environment = {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_LFS_SKIP_SMUDGE": "1",
        "GIT_CONFIG_COUNT": "0",
        "GIT_ALLOW_PROTOCOL": "",
    }

    def apply(
        self,
        workspace: ExecutionWorkspace,
        patch: CandidatePatch,
        allowed_paths: set[str],
    ) -> PatchApplicationResult:
        norm_allowed = {normalize_patch_path(p) for p in allowed_paths}
        validation = validate_patch(
            patch.unified_diff,
            allowed_paths,
            allowed_new_test_paths={p for p in norm_allowed if is_approved_new_test_path(p)},
            allowed_new_source_paths={p for p in norm_allowed if is_approved_new_source_path(p)},
        )
        if not validation.valid:
            return PatchApplicationResult(
                applied=False,
                changed_paths=validation.changed_paths,
                error="; ".join(validation.errors),
            )

        root = workspace.workspace_path.resolve()
        if not root.exists() or not root.is_dir():
            return PatchApplicationResult(applied=False, error="isolated workspace does not exist")

        env = {
            "PATH": os.environ.get("PATH", os.defpath),
            "HOME": "/var/empty",
            "TMPDIR": str(root.parent),
            **self._safe_environment,
        }

        head_check = self._run_git(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            env,
        )
        if head_check.returncode != 0 or head_check.stdout.strip() != workspace.expected_commit_sha:
            return PatchApplicationResult(
                applied=False,
                changed_paths=validation.changed_paths,
                error="workspace HEAD does not match expected commit SHA",
            )

        for rel_path in validation.changed_paths:
            if not self._is_safe_target_path(root, rel_path):
                return PatchApplicationResult(
                    applied=False,
                    changed_paths=validation.changed_paths,
                    error=f"symlink or path escape detected for {rel_path}",
                )

        raw_diff_bytes = patch.unified_diff.encode("utf-8")
        check_proc = self._run_git(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "core.hooksPath=/dev/null",
                "apply",
                "--check",
                "--whitespace=nowarn",
                "-",
            ],
            env,
            stdin_bytes=raw_diff_bytes,
        )
        apply_bytes = raw_diff_bytes
        crlf_paths: tuple[str, ...] = ()
        if check_proc.returncode != 0:
            adapted_bytes, crlf_paths = self._adapt_line_endings_for_workspace(
                root,
                patch.unified_diff,
            )
            rechecked = False
            if adapted_bytes is not None:
                recheck_proc = self._run_git(
                    [
                        "git",
                        "-C",
                        str(root),
                        "-c",
                        "core.hooksPath=/dev/null",
                        "apply",
                        "--check",
                        "--whitespace=nowarn",
                        "-",
                    ],
                    env,
                    stdin_bytes=adapted_bytes,
                )
                if recheck_proc.returncode == 0:
                    apply_bytes = adapted_bytes
                    rechecked = True

            if not rechecked:
                realigned_bytes, realigned_crlf = self._realign_hunk_headers_for_workspace(
                    root,
                    patch.unified_diff,
                )
                if realigned_bytes is None:
                    return PatchApplicationResult(
                        applied=False,
                        changed_paths=validation.changed_paths,
                        error="git apply --check rejected the candidate patch",
                    )
                recheck_proc2 = self._run_git(
                    [
                        "git",
                        "-C",
                        str(root),
                        "-c",
                        "core.hooksPath=/dev/null",
                        "apply",
                        "--check",
                        "--whitespace=nowarn",
                        "-",
                    ],
                    env,
                    stdin_bytes=realigned_bytes,
                )
                if recheck_proc2.returncode != 0:
                    return PatchApplicationResult(
                        applied=False,
                        changed_paths=validation.changed_paths,
                        error="git apply --check rejected the candidate patch",
                    )
                apply_bytes = realigned_bytes
                crlf_paths = realigned_crlf

        apply_proc = self._run_git(
            [
                "git",
                "-C",
                str(root),
                "apply",
                "--whitespace=nowarn",
                "-",
            ],
            env,
            stdin_bytes=apply_bytes,
        )
        if apply_proc.returncode != 0:
            return PatchApplicationResult(
                applied=False,
                changed_paths=validation.changed_paths,
                error="git apply failed inside isolated workspace",
            )

        if crlf_paths:
            diff_check_proc = self._run_git(
                [
                    "git",
                    "-C",
                    str(root),
                    "-c",
                    "core.whitespace=cr-at-eol,-blank-at-eol",
                    "diff",
                    "--check",
                    "--",
                    *crlf_paths,
                ],
                env,
            )
            if diff_check_proc.returncode != 0:
                return PatchApplicationResult(
                    applied=False,
                    changed_paths=validation.changed_paths,
                    error="git diff --check failed after CRLF-aware patch application",
                )

        return PatchApplicationResult(applied=True, changed_paths=validation.changed_paths)

    @staticmethod
    def _is_safe_target_path(workspace_root: Path, rel_path: str) -> bool:
        pure = PurePosixPath(rel_path)
        current = workspace_root
        for part in pure.parts:
            current = current / part
            if current.is_symlink():
                return False
            if current.exists():
                try:
                    current.resolve().relative_to(workspace_root)
                except ValueError:
                    return False
        return True

    @classmethod
    def _adapt_line_endings_for_workspace(
        cls,
        root: Path,
        unified_diff: str,
    ) -> tuple[bytes | None, tuple[str, ...]]:
        try:
            sections = _parse_diff_sections(unified_diff)
        except ValueError:
            return None, ()

        adapted_any = False
        crlf_paths: list[str] = []
        out_chunks: list[bytes] = []

        for sec in sections:
            target = root / sec.path
            if not target.is_file():
                out_chunks.append("".join(sec.raw_lines).encode("utf-8"))
                continue

            raw_bytes = target.read_bytes()
            has_crlf = b"\r\n" in raw_bytes
            has_bare_lf = b"\n" in raw_bytes.replace(b"\r\n", b"")

            if not has_crlf:
                out_chunks.append("".join(sec.raw_lines).encode("utf-8"))
                continue

            if not has_bare_lf:
                section_bytes, section_adapted = cls._adapt_pure_crlf_section(sec.raw_lines)
                out_chunks.append(section_bytes)
                if section_adapted:
                    adapted_any = True
                    crlf_paths.append(sec.path)
                continue

            section_bytes, section_adapted = cls._adapt_mixed_section(raw_bytes, sec.raw_lines)
            if section_bytes is None:
                return None, ()
            out_chunks.append(section_bytes)
            if section_adapted:
                adapted_any = True
                crlf_paths.append(sec.path)

        if not adapted_any:
            return None, ()
        return b"".join(out_chunks), tuple(crlf_paths)

    @staticmethod
    def _adapt_pure_crlf_section(raw_lines: tuple[str, ...]) -> tuple[bytes, bool]:
        chunks: list[bytes] = []
        adapted = False
        in_hunk = False
        total = len(raw_lines)
        for idx, line in enumerate(raw_lines):
            stripped = line.rstrip("\r\n")
            if stripped.startswith("@@ "):
                in_hunk = True
                chunks.append((stripped + "\n").encode("utf-8"))
                continue
            if not in_hunk or stripped == r"\ No newline at end of file":
                chunks.append((stripped + "\n").encode("utf-8"))
                continue
            if stripped.startswith((" ", "-", "+")):
                next_is_no_nl = (
                    idx + 1 < total
                    and raw_lines[idx + 1].rstrip("\r\n") == r"\ No newline at end of file"
                )
                ending = "\n" if next_is_no_nl else "\r\n"
                if ending == "\r\n":
                    adapted = True
                chunks.append((stripped + ending).encode("utf-8"))
                continue
            chunks.append((stripped + "\n").encode("utf-8"))
        return b"".join(chunks), adapted

    @staticmethod
    def _adapt_mixed_section(
        raw_bytes: bytes,
        raw_lines: tuple[str, ...],
    ) -> tuple[bytes | None, bool]:
        file_lines = raw_bytes.splitlines(keepends=True)
        file_stripped = [fl.rstrip(b"\r\n") for fl in file_lines]
        chunks: list[bytes] = []
        adapted = False

        idx = 0
        total = len(raw_lines)
        while idx < total:
            line = raw_lines[idx]
            stripped = line.rstrip("\r\n")
            hm = _HUNK_HEADER_RE.match(stripped)
            if not hm:
                chunks.append((stripped + "\n").encode("utf-8"))
                idx += 1
                continue

            old_start = int(hm.group("old_start"))
            chunks.append((stripped + "\n").encode("utf-8"))
            idx += 1

            hunk_lines: list[str] = []
            while idx < total and not raw_lines[idx].startswith("@@ "):
                hunk_lines.append(raw_lines[idx])
                idx += 1

            old_targets: list[bytes] = []
            for hline in hunk_lines:
                hstripped = hline.rstrip("\r\n")
                if hstripped == r"\ No newline at end of file":
                    continue
                if hstripped.startswith((" ", "-")):
                    old_targets.append(hstripped[1:].encode("utf-8"))

            match_idx: int | None = None
            if old_targets:
                preferred = max(0, old_start - 1)
                n_old = len(old_targets)
                if (
                    preferred + n_old <= len(file_stripped)
                    and file_stripped[preferred : preferred + n_old] == old_targets
                ):
                    match_idx = preferred
                else:
                    candidates = [
                        pos
                        for pos in range(0, len(file_stripped) - n_old + 1)
                        if file_stripped[pos : pos + n_old] == old_targets
                    ]
                    if len(candidates) != 1:
                        return None, False
                    match_idx = candidates[0]

                matched_slice = file_lines[match_idx : match_idx + n_old]
                matched_endings = [
                    b"\r\n" if fl.endswith(b"\r\n") else b"\n"
                    for fl in matched_slice
                ]
                has_plus = any(hl.rstrip("\r\n").startswith("+") for hl in hunk_lines)
                distinct_endings = set(matched_endings)
                if has_plus and len(distinct_endings) > 1:
                    return None, False
                add_ending = next(iter(distinct_endings)) if distinct_endings else b"\n"
            else:
                matched_endings = []
                if file_lines:
                    ref_idx = min(max(0, old_start - 1), len(file_lines) - 1)
                    add_ending = b"\r\n" if file_lines[ref_idx].endswith(b"\r\n") else b"\n"
                else:
                    add_ending = b"\n"

            old_cursor = 0
            for h_idx, hline in enumerate(hunk_lines):
                hstripped = hline.rstrip("\r\n")
                if hstripped == r"\ No newline at end of file":
                    chunks.append(b"\\ No newline at end of file\n")
                    continue
                next_is_no_nl = (
                    h_idx + 1 < len(hunk_lines)
                    and hunk_lines[h_idx + 1].rstrip("\r\n") == r"\ No newline at end of file"
                )
                if hstripped.startswith((" ", "-")):
                    ending = b"\n" if next_is_no_nl else matched_endings[old_cursor]
                    old_cursor += 1
                    if ending == b"\r\n":
                        adapted = True
                    chunks.append(hstripped.encode("utf-8") + ending)
                elif hstripped.startswith("+"):
                    ending = b"\n" if next_is_no_nl else add_ending
                    if ending == b"\r\n":
                        adapted = True
                    chunks.append(hstripped.encode("utf-8") + ending)
                else:
                    chunks.append((hstripped + "\n").encode("utf-8"))

        return b"".join(chunks), adapted

    @classmethod
    def _realign_hunk_headers_for_workspace(
        cls,
        root: Path,
        unified_diff: str,
    ) -> tuple[bytes | None, tuple[str, ...]]:
        """Realign off-by-N hunk start lines when context matches uniquely in target files."""
        try:
            sections = _parse_diff_sections(unified_diff)
        except ValueError:
            return None, ()

        changed_any = False
        crlf_paths: list[str] = []
        out_chunks: list[bytes] = []

        for sec in sections:
            target = root / sec.path
            if not target.is_file():
                out_chunks.append("".join(sec.raw_lines).encode("utf-8"))
                continue

            raw_bytes = target.read_bytes()
            file_lines = raw_bytes.splitlines(keepends=True)
            file_stripped = [fl.rstrip(b"\r\n") for fl in file_lines]

            idx = 0
            total = len(sec.raw_lines)
            cursor = 0
            delta = 0
            sec_chunks: list[bytes] = []
            sec_crlf = False

            while idx < total:
                line = sec.raw_lines[idx]
                stripped = line.rstrip("\r\n")
                hm = _HUNK_HEADER_RE.match(stripped)
                if not hm:
                    sec_chunks.append((stripped + "\n").encode("utf-8"))
                    idx += 1
                    continue

                old_start = int(hm.group("old_start"))
                suffix = stripped[hm.end():]
                idx += 1

                hunk_lines: list[str] = []
                while idx < total and not sec.raw_lines[idx].startswith("@@ "):
                    hunk_lines.append(sec.raw_lines[idx])
                    idx += 1

                old_targets: list[bytes] = []
                new_count = 0
                for hline in hunk_lines:
                    hstripped = hline.rstrip("\r\n")
                    if hstripped == r"\ No newline at end of file":
                        continue
                    if hstripped.startswith(" "):
                        old_targets.append(hstripped[1:].encode("utf-8"))
                        new_count += 1
                    elif hstripped.startswith("-"):
                        old_targets.append(hstripped[1:].encode("utf-8"))
                    elif hstripped.startswith("+"):
                        new_count += 1

                n_old = len(old_targets)
                if n_old == 0:
                    return None, ()

                preferred = max(0, old_start - 1)
                if (
                    preferred >= cursor
                    and preferred + n_old <= len(file_stripped)
                    and file_stripped[preferred : preferred + n_old] == old_targets
                ):
                    match_idx = preferred
                    matched_endings = [
                        b"\r\n" if fl.endswith(b"\r\n") else b"\n"
                        for fl in file_lines[match_idx : match_idx + n_old]
                    ]
                else:
                    candidates = [
                        pos
                        for pos in range(cursor, len(file_stripped) - n_old + 1)
                        if file_stripped[pos : pos + n_old] == old_targets
                    ]
                    if len(candidates) != 1:
                        return None, ()
                    match_idx = candidates[0]
                    matched_endings = [
                        b"\r\n" if fl.endswith(b"\r\n") else b"\n"
                        for fl in file_lines[match_idx : match_idx + n_old]
                    ]
                    changed_any = True

                distinct_endings = set(matched_endings)
                has_plus = any(hl.rstrip("\r\n").startswith("+") for hl in hunk_lines)
                if has_plus and len(distinct_endings) > 1:
                    return None, ()
                add_ending = next(iter(distinct_endings)) if distinct_endings else b"\n"

                fixed_old_start = match_idx + 1
                fixed_new_start = fixed_old_start + delta
                trailing_ctx: bytes | None = None
                if (
                    match_idx != preferred
                    and hunk_lines
                    and hunk_lines[-1].rstrip("\r\n").startswith(("+", "-"))
                    and match_idx + n_old < len(file_lines)
                ):
                    trailing_ctx = file_lines[match_idx + n_old]
                    n_old += 1
                    new_count += 1
                    changed_any = True
                delta += new_count - n_old
                cursor = match_idx + n_old

                rebuilt_header = (
                    f"@@ -{fixed_old_start},{n_old} +{fixed_new_start},{new_count} @@{suffix}\n"
                )
                if rebuilt_header != line:
                    changed_any = True
                sec_chunks.append(rebuilt_header.encode("utf-8"))

                old_cursor = 0
                for h_idx, hline in enumerate(hunk_lines):
                    hstripped = hline.rstrip("\r\n")
                    if hstripped == r"\ No newline at end of file":
                        sec_chunks.append(b"\\ No newline at end of file\n")
                        continue
                    next_is_no_nl = (
                        h_idx + 1 < len(hunk_lines)
                        and hunk_lines[h_idx + 1].rstrip("\r\n") == r"\ No newline at end of file"
                    )
                    if hstripped.startswith((" ", "-")):
                        ending = b"\n" if next_is_no_nl else matched_endings[old_cursor]
                        old_cursor += 1
                        if ending == b"\r\n":
                            sec_crlf = True
                        sec_chunks.append(hstripped.encode("utf-8") + ending)
                    elif hstripped.startswith("+"):
                        ending = b"\n" if next_is_no_nl else add_ending
                        if ending == b"\r\n":
                            sec_crlf = True
                        sec_chunks.append(hstripped.encode("utf-8") + ending)
                    else:
                        sec_chunks.append((hstripped + "\n").encode("utf-8"))
                if trailing_ctx is not None:
                    if trailing_ctx.endswith(b"\r\n"):
                        sec_crlf = True
                    sec_chunks.append(b" " + trailing_ctx)

            if sec_crlf:
                crlf_paths.append(sec.path)
            out_chunks.extend(sec_chunks)

        if not changed_any:
            return None, ()
        return b"".join(out_chunks), tuple(crlf_paths)

    @staticmethod
    def _run_git(
        command: list[str],
        env: dict[str, str],
        *,
        stdin_text: str | None = None,
        stdin_bytes: bytes | None = None,
    ) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
        if stdin_bytes is not None:
            return subprocess.run(
                command,
                input=stdin_bytes,
                capture_output=True,
                text=False,
                timeout=30,
                env=env,
            )
        return subprocess.run(
            command,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )
