"""Deterministic, non-executing Python AST structural validation for candidate patches."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Sequence

from app.agents.models import FixPlan, PatchValidation
from app.agents.patch_validator import normalize_patch_path
from app.agents.source_window import SourceWindowError, SourceWindowProvider
from app.parsing.python_ast import PythonAstParser

_DIFF_HEADER = re.compile(r"^diff --git a/(.+) b/(.+)$")
_HUNK_HEADER = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?: .*)?$"
)


@dataclass(frozen=True, slots=True)
class _ParsedHunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    body_lines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _FilePatchSection:
    path: str
    is_new_file: bool
    hunks: tuple[_ParsedHunk, ...]


@dataclass(frozen=True, slots=True)
class _SymbolSnapshot:
    qualified_name: str
    short_name: str
    kind: str
    parent_name: str | None
    line_start: int
    line_end: int
    ast_dump: str
    body_stmt_dumps: tuple[str, ...]


def _parse_diff_sections(unified_diff: str) -> tuple[_FilePatchSection, ...]:
    lines = unified_diff.splitlines(keepends=True)
    sections: list[_FilePatchSection] = []
    idx = 0
    while idx < len(lines):
        match = _DIFF_HEADER.match(lines[idx].rstrip("\r\n"))
        if not match:
            idx += 1
            continue
        path = normalize_patch_path(match.group(2))
        idx += 1
        is_new_file = False
        while idx < len(lines) and not lines[idx].startswith("--- "):
            if lines[idx].startswith("new file mode "):
                is_new_file = True
            idx += 1
        if idx + 1 >= len(lines):
            break
        if lines[idx].rstrip("\r\n") == "--- /dev/null":
            is_new_file = True
        idx += 2
        hunks: list[_ParsedHunk] = []
        while idx < len(lines) and not lines[idx].startswith("diff --git "):
            raw_line = lines[idx].rstrip("\r\n")
            if raw_line.startswith("@@ "):
                hm = _HUNK_HEADER.fullmatch(raw_line)
                if hm:
                    old_start = int(hm.group("old_start"))
                    old_count = int(hm.group("old_count") or 1)
                    new_start = int(hm.group("new_start"))
                    new_count = int(hm.group("new_count") or 1)
                    idx += 1
                    body: list[str] = []
                    while idx < len(lines) and not lines[idx].startswith(("diff --git ", "@@ ")):
                        body.append(lines[idx])
                        idx += 1
                    hunks.append(_ParsedHunk(old_start, old_count, new_start, new_count, tuple(body)))
                    continue
            idx += 1
        sections.append(_FilePatchSection(path=path, is_new_file=is_new_file, hunks=tuple(hunks)))
    return tuple(sections)


def _apply_hunks_in_memory(
    original_text: str,
    section: _FilePatchSection,
) -> tuple[str | None, tuple[tuple[int, int], ...], str | None]:
    """Apply parsed hunks in memory and return (new_text, changed_old_ranges, error_diagnostic)."""
    if section.is_new_file:
        added: list[str] = []
        for hunk in section.hunks:
            for line in hunk.body_lines:
                if line.startswith("+"):
                    added.append(line[1:])
        return "".join(added), (), None

    orig_lines = original_text.splitlines(keepends=True)
    result: list[str] = []
    cursor = 0
    changed_ranges: list[tuple[int, int]] = []

    for hunk in section.hunks:
        start_idx = max(0, hunk.old_start - 1)
        if start_idx < cursor or start_idx > len(orig_lines):
            return (
                None,
                (),
                f"Hunk in {section.path} at line {hunk.old_start} is out of bounds for file ({len(orig_lines)} lines).",
            )
        result.extend(orig_lines[cursor:start_idx])
        cursor = start_idx

        first_change_line: int | None = None
        last_change_line: int | None = None
        for raw in hunk.body_lines:
            if raw.startswith("\\"):
                continue
            prefix = raw[:1]
            content = raw[1:]
            if prefix in (" ", "-"):
                if cursor >= len(orig_lines):
                    return (
                        None,
                        (),
                        f"Hunk in {section.path} at line {hunk.old_start} exceeds file length ({len(orig_lines)} lines).",
                    )
                if orig_lines[cursor].rstrip("\r\n") != content.rstrip("\r\n"):
                    return (
                        None,
                        (),
                        f"Hunk context mismatch in {section.path} at line {cursor + 1}: "
                        "patch context does not match the target commit source.",
                    )
                if prefix == " ":
                    result.append(orig_lines[cursor])
                else:
                    line_no = cursor + 1
                    first_change_line = line_no if first_change_line is None else first_change_line
                    last_change_line = line_no
                cursor += 1
            elif prefix == "+":
                result.append(content)
                line_no = cursor + 1
                first_change_line = line_no if first_change_line is None else first_change_line
                last_change_line = max(last_change_line or line_no, line_no)
        if first_change_line is not None and last_change_line is not None:
            changed_ranges.append((first_change_line, last_change_line))

    result.extend(orig_lines[cursor:])
    return "".join(result), tuple(changed_ranges), None


def _collect_symbols(source: str, path: str) -> tuple[dict[str, _SymbolSnapshot], str | None]:
    parsed = PythonAstParser().parse_source(source, path)
    if parsed.error:
        return {}, parsed.error
    tree = ast.parse(source, filename=path, type_comments=True)
    snapshots: dict[str, _SymbolSnapshot] = {}

    def _walk(body: Sequence[ast.AST], parents: tuple[str, ...], in_function: bool, in_class: bool) -> None:
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            qname = ".".join((*parents, node.name)) if parents else node.name
            if isinstance(node, ast.ClassDef):
                kind = "nested_class" if in_function or in_class else "class"
            elif in_function:
                kind = "nested_function"
            elif in_class:
                kind = "method"
            else:
                kind = "function"
            body_stmts = tuple(ast.dump(stmt, include_attributes=False) for stmt in node.body)
            snapshots[qname] = _SymbolSnapshot(
                qualified_name=qname,
                short_name=node.name,
                kind=kind,
                parent_name=parents[-1] if parents else None,
                line_start=node.lineno,
                line_end=node.end_lineno or node.lineno,
                ast_dump=ast.dump(node, include_attributes=False),
                body_stmt_dumps=body_stmts,
            )
            _walk(
                node.body,
                (*parents, node.name),
                in_function or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)),
                isinstance(node, ast.ClassDef),
            )

    _walk(tree.body, (), False, False)
    return snapshots, None


def validate_python_patch_structure(
    unified_diff: str,
    plan: FixPlan,
    repository_id: str,
    commit_sha: str,
    source_provider: SourceWindowProvider,
) -> PatchValidation:
    """Validate reconstructed Python AST structure against FixPlan without executing code."""
    sections = _parse_diff_sections(unified_diff)
    changed_paths = tuple(section.path for section in sections)
    errors: list[str] = []
    diagnostics: list[str] = []

    for section in sections:
        if not section.path.endswith(".py"):
            continue

        if section.is_new_file:
            file_exists_fn = getattr(source_provider, "file_exists", None)
            if not callable(file_exists_fn):
                errors.append("source file unavailable for structural validation")
                diagnostics.append(f"Unable to verify whether {section.path} already exists at pinned commit.")
                continue
            try:
                already_exists = bool(file_exists_fn(repository_id, commit_sha, section.path))
            except SourceWindowError as error:
                errors.append("source file unavailable for structural validation")
                diagnostics.append(f"Unable to verify whether {section.path} exists at pinned commit: {error}")
                continue
            if already_exists:
                errors.append("new file patch targets an existing repository file")
                diagnostics.append(
                    f"Target file {section.path} already exists at pinned commit; "
                    "modify the existing file instead of using 'new file mode 100644' / '--- /dev/null'."
                )
                continue
            original_text = ""
        else:
            try:
                original_text_opt = source_provider.read_file(repository_id, commit_sha, section.path)
            except SourceWindowError as error:
                errors.append("source file unavailable for structural validation")
                diagnostics.append(f"Unable to read {section.path} at pinned commit: {error}")
                continue
            if original_text_opt is None:
                errors.append("source file unavailable for structural validation")
                diagnostics.append(f"Target source file {section.path} could not be read at pinned commit.")
                continue
            original_text = original_text_opt

        reconstructed_text, changed_ranges, apply_diag = _apply_hunks_in_memory(original_text, section)
        if reconstructed_text is None:
            errors.append("patch hunk does not match target file context")
            if apply_diag:
                diagnostics.append(apply_diag)
            continue

        orig_symbols, orig_err = _collect_symbols(original_text, section.path) if original_text else ({}, None)
        if orig_err:
            errors.append("source file has unsupported python syntax")
            diagnostics.append(f"Original {section.path} could not be parsed ({orig_err}).")
            continue

        rec_symbols, rec_err = _collect_symbols(reconstructed_text, section.path)
        if rec_err:
            errors.append("invalid python syntax in patched file")
            diagnostics.append(
                f"Patched {section.path} has invalid Python syntax ({rec_err}). "
                "Ensure valid Python indentation and complete function bodies."
            )
            continue

        authorized_modify = {
            c.symbol_name
            for c in plan.changes
            if normalize_patch_path(c.path) == section.path and c.change_type == "modify"
        }

        new_top_symbols = [
            sym
            for qname, sym in rec_symbols.items()
            if qname not in orig_symbols and sym.kind in {"function", "class"}
        ]

        # 1. Reject newly introduced test functions/classes nested inside existing functions/classes.
        for qname, sym in rec_symbols.items():
            if qname in orig_symbols:
                continue
            if sym.kind in {"nested_function", "nested_class"} and (
                sym.short_name.startswith("test_") or sym.short_name.startswith("Test")
            ):
                errors.append("new test function nested inside existing function")
                diagnostics.append(
                    f"New test '{sym.short_name}' in {section.path} (line {sym.line_start}) is nested inside "
                    f"'{sym.parent_name}'. Move it to module level after the enclosing function ends."
                )

        # 2. Reject unintended modifications or deletions of unrelated existing functions/classes.
        for qname, orig_sym in orig_symbols.items():
            if orig_sym.kind not in {"function", "method", "class"}:
                continue
            rec_sym = rec_symbols.get(qname)
            if rec_sym is None:
                errors.append("unintended modification to existing function")
                diagnostics.append(
                    f"Existing {orig_sym.kind} '{qname}' in {section.path} was removed or renamed without authorization."
                )
                continue
            if orig_sym.ast_dump != rec_sym.ast_dump and qname not in authorized_modify:
                errors.append("unintended modification to existing function")
                diagnostics.append(
                    f"Existing {orig_sym.kind} '{qname}' in {section.path} was modified, "
                    "but it is not an authorized modification target in FixPlan."
                )

        # 3. Detect an existing function body being split or transferred into a newly introduced definition.
        for qname, orig_sym in orig_symbols.items():
            if orig_sym.kind not in {"function", "method", "class"}:
                continue
            rec_sym = rec_symbols.get(qname)
            if rec_sym is None or orig_sym.ast_dump == rec_sym.ast_dump:
                continue

            split_by_span = any(
                orig_sym.line_start < start_line <= orig_sym.line_end
                for start_line, _ in changed_ranges
            ) and bool(new_top_symbols)

            orig_stmt_set = set(orig_sym.body_stmt_dumps)
            rec_stmt_set = set(rec_sym.body_stmt_dumps)
            lost_stmts = orig_stmt_set - rec_stmt_set
            transferred_to_new = any(
                bool(lost_stmts & set(new_sym.body_stmt_dumps))
                for new_sym in new_top_symbols
            )

            if split_by_span or transferred_to_new:
                errors.append("new test function splits existing function")
                diagnostics.append(
                    f"Existing {orig_sym.kind} '{qname}' (lines {orig_sym.line_start}-{orig_sym.line_end} in {section.path}) "
                    f"was split by a newly inserted top-level definition. Keep '{qname}' completely intact and insert new "
                    f"module-level test functions after line {orig_sym.line_end}."
                )

    return PatchValidation(
        valid=not errors,
        errors=tuple(dict.fromkeys(errors)),
        changed_paths=changed_paths,
        diagnostics=tuple(dict.fromkeys(diagnostics)),
    )


def _is_unambiguous_added_line(
    raw_line: str,
    *,
    prev_is_plus: bool,
    next_is_plus: bool,
    orig_lines: list[str],
    cursor: int,
) -> bool:
    stripped = raw_line.rstrip("\r\n")
    if stripped == "":
        return prev_is_plus and next_is_plus
    window_start = max(0, cursor - 2)
    window_end = min(len(orig_lines), cursor + 3)
    nearby_orig = {line.rstrip("\r\n") for line in orig_lines[window_start:window_end]}
    if stripped in nearby_orig:
        return False
    if stripped.startswith(("def ", "async def ", "class ", "@")):
        return prev_is_plus or next_is_plus
    return False


def normalize_unambiguous_added_lines(
    unified_diff: str,
    repository_id: str,
    commit_sha: str,
    source_provider: SourceWindowProvider,
) -> str:
    """Deterministically prepend '+' only to provably unambiguous added lines missing a diff prefix."""
    lines = unified_diff.splitlines(keepends=True)
    out: list[str] = []
    idx = 0
    while idx < len(lines):
        match = _DIFF_HEADER.match(lines[idx].rstrip("\r\n"))
        if not match:
            out.append(lines[idx])
            idx += 1
            continue

        norm_path = normalize_patch_path(match.group(2))
        section_start = idx
        idx += 1
        is_new_file = False
        while idx < len(lines) and not lines[idx].startswith("--- "):
            if lines[idx].startswith("new file mode "):
                is_new_file = True
            idx += 1
        if idx + 1 >= len(lines):
            out.extend(lines[section_start:])
            break
        if lines[idx].rstrip("\r\n") == "--- /dev/null":
            is_new_file = True
        idx += 2

        if not norm_path.endswith(".py"):
            while idx < len(lines) and not lines[idx].startswith("diff --git "):
                idx += 1
            out.extend(lines[section_start:idx])
            continue

        orig_lines: list[str] = []
        if not is_new_file:
            try:
                original_text = source_provider.read_file(repository_id, commit_sha, norm_path)
            except SourceWindowError:
                return unified_diff
            if original_text is None:
                return unified_diff
            orig_lines = original_text.splitlines(keepends=True)

        out.extend(lines[section_start:idx])
        while idx < len(lines) and not lines[idx].startswith("diff --git "):
            raw_line = lines[idx]
            hm = _HUNK_HEADER.fullmatch(raw_line.rstrip("\r\n"))
            if not hm:
                out.append(raw_line)
                idx += 1
                continue

            out.append(raw_line)
            cursor = max(0, int(hm.group("old_start")) - 1)
            idx += 1
            hunk_start = idx
            while idx < len(lines) and not lines[idx].startswith(("diff --git ", "@@ ")):
                idx += 1
            hunk_body = lines[hunk_start:idx]

            prev_is_plus = False
            for pos, body_line in enumerate(hunk_body):
                if body_line.startswith((" ", "-")):
                    out.append(body_line)
                    cursor += 1
                    prev_is_plus = False
                elif body_line.startswith("\\"):
                    out.append(body_line)
                    prev_is_plus = False
                elif body_line.startswith("+"):
                    out.append(body_line)
                    prev_is_plus = True
                else:
                    next_is_plus = pos + 1 < len(hunk_body) and hunk_body[pos + 1].startswith("+")
                    if _is_unambiguous_added_line(
                        body_line,
                        prev_is_plus=prev_is_plus,
                        next_is_plus=next_is_plus,
                        orig_lines=orig_lines,
                        cursor=cursor,
                    ):
                        out.append("+" + body_line)
                        prev_is_plus = True
                    else:
                        out.append(body_line)
                        prev_is_plus = False

    return "".join(out)
