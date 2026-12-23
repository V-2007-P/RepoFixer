"""Deterministic AST-based structured-edit resolver and unified-diff renderer."""

from __future__ import annotations

import ast
import difflib
from dataclasses import dataclass

from app.agents.ast_validator import _apply_hunks_in_memory, _parse_diff_sections
from app.agents.models import AddDefinitionEdit, CandidateEdits, FixPlan
from app.agents.patch_validator import normalize_patch_path
from app.agents.source_window import SourceWindowError, SourceWindowProvider
from app.parsing.models import CodeSymbol
from app.parsing.python_ast import PythonAstParser


class EditResolutionError(ValueError):
    """Raised when a structured edit cannot be safely resolved against the pinned source."""

    def __init__(self, code: str, diagnostic: str) -> None:
        super().__init__(diagnostic)
        self.code = code
        self.diagnostic = diagnostic


@dataclass(frozen=True, slots=True)
class ResolvedEditResult:
    """Deterministic output of resolving structured edits against pinned source."""

    path: str
    original_text: str
    candidate_text: str
    unified_diff: str


def _detect_line_ending(text: str, *, context: str) -> tuple[str, bool]:
    """Return (newline_str, had_trailing_newline) or fail safely on mixed/CR-only line endings."""
    if "\x00" in text:
        raise EditResolutionError("binary_source_unsupported", f"{context} contains NUL bytes.")
    raw_lines = text.splitlines(keepends=True)
    has_crlf = False
    has_lf = False
    for line in raw_lines:
        if line.endswith("\r\n"):
            has_crlf = True
            if "\r" in line[:-2]:
                raise EditResolutionError("unsupported_line_endings", f"{context} contains unsupported CR line endings.")
        elif line.endswith("\n"):
            has_lf = True
            if "\r" in line[:-1]:
                raise EditResolutionError("unsupported_line_endings", f"{context} contains unsupported CR line endings.")
        elif "\r" in line:
            raise EditResolutionError("unsupported_line_endings", f"{context} contains unsupported CR line endings.")
    if has_crlf and has_lf:
        raise EditResolutionError("unsupported_line_endings", f"{context} has mixed CRLF/LF line endings.")
    newline = "\r\n" if has_crlf else "\n"
    return newline, text.endswith(("\n", "\r\n"))


def validate_definition_code(code: str, *, newline: str = "\n") -> list[str]:
    """Validate that candidate code contains only unindented top-level Python definitions."""
    if not code or not code.strip():
        raise EditResolutionError("invalid_edit_code", "Candidate definition code is empty.")
    _detect_line_ending(code, context="Candidate code")

    lines = code.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        raise EditResolutionError("invalid_edit_code", "Candidate definition code is empty.")
    if lines[0][:1] in (" ", "\t"):
        raise EditResolutionError(
            "invalid_edit_code",
            "Candidate definition must not have leading indentation at module level.",
        )

    normalized_source = "\n".join(lines) + "\n"
    try:
        tree = ast.parse(normalized_source, mode="exec", type_comments=True)
    except (SyntaxError, ValueError) as error:
        detail = f"line {error.lineno}" if isinstance(error, SyntaxError) and error.lineno else "syntax error"
        raise EditResolutionError(
            "invalid_edit_code",
            f"Candidate definition has invalid Python syntax ({detail}).",
        ) from error

    if not tree.body:
        raise EditResolutionError(
            "invalid_edit_code",
            "Candidate code must contain at least one top-level Python function or class definition.",
        )

    for stmt in tree.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            raise EditResolutionError(
                "invalid_edit_code",
                f"Candidate code may only contain top-level function or class definitions, not {type(stmt).__name__}.",
            )
        if stmt.col_offset != 0 or any(dec.col_offset != 0 for dec in stmt.decorator_list):
            raise EditResolutionError(
                "invalid_edit_code",
                "Candidate definition and its decorators must have zero leading indentation.",
            )

    return [f"{line}{newline}" for line in lines]


def _resolve_module_anchor(original_text: str, path: str, anchor_symbol: str) -> tuple[CodeSymbol, tuple[CodeSymbol, ...]]:
    parsed = PythonAstParser().parse_source(original_text, path)
    if parsed.error:
        raise EditResolutionError(
            "invalid_source_syntax",
            f"Original {path} could not be parsed ({parsed.error}).",
        )
    matches = [
        sym for sym in parsed.symbols if sym.name == anchor_symbol or sym.qualified_name == anchor_symbol
    ]
    if not matches:
        raise EditResolutionError(
            "anchor_not_found",
            f"Anchor symbol '{anchor_symbol}' was not found in {path}.",
        )
    if len(matches) > 1:
        raise EditResolutionError(
            "ambiguous_anchor",
            f"Anchor symbol '{anchor_symbol}' is ambiguous in {path} ({len(matches)} matching symbols).",
        )
    anchor = matches[0]
    if anchor.kind not in {"function", "class"}:
        raise EditResolutionError(
            "invalid_anchor_scope",
            f"Anchor symbol '{anchor_symbol}' in {path} is a '{anchor.kind}', "
            "but scope='module' requires a module-level function or class.",
        )
    return anchor, parsed.symbols


def _module_ast_dumps(source: str, path: str) -> dict[str, str]:
    tree = ast.parse(source, filename=path, type_comments=True)
    dumps: dict[str, str] = {}

    def _walk(body: list[ast.stmt], parents: tuple[str, ...]) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qname = ".".join((*parents, node.name)) if parents else node.name
                dumps[qname] = ast.dump(node, include_attributes=False)
                _walk(node.body, (*parents, node.name))

    _walk(tree.body, ())
    return dumps


def _verify_preservation_invariants(
    original_text: str,
    candidate_text: str,
    path: str,
    anchor: CodeSymbol,
) -> None:
    parser = PythonAstParser()
    orig_parsed = parser.parse_source(original_text, path)
    cand_parsed = parser.parse_source(candidate_text, path)
    if orig_parsed.error or cand_parsed.error:
        raise EditResolutionError(
            "invariant_violation",
            f"Candidate {path} failed Python AST parsing after edit resolution ({cand_parsed.error}).",
        )

    orig_lines = original_text.splitlines(keepends=True)
    cand_lines = candidate_text.splitlines(keepends=True)
    cand_by_qname = {sym.qualified_name: sym for sym in cand_parsed.symbols}

    cand_anchor = cand_by_qname.get(anchor.qualified_name)
    if cand_anchor is None or cand_anchor.kind not in {"function", "class"}:
        raise EditResolutionError(
            "invariant_violation",
            f"Anchor symbol '{anchor.qualified_name}' was missing or altered after edit resolution.",
        )

    orig_anchor_slice = "".join(orig_lines[anchor.line_start - 1 : anchor.line_end])
    cand_anchor_slice = "".join(cand_lines[cand_anchor.line_start - 1 : cand_anchor.line_end])
    if orig_anchor_slice != cand_anchor_slice:
        raise EditResolutionError(
            "invariant_violation",
            f"Anchor symbol '{anchor.qualified_name}' was modified instead of preserved unchanged.",
        )

    orig_dumps = _module_ast_dumps(original_text, path)
    cand_dumps = _module_ast_dumps(candidate_text, path)
    for qname, dump in orig_dumps.items():
        if cand_dumps.get(qname) != dump:
            raise EditResolutionError(
                "invariant_violation",
                f"Existing symbol '{qname}' in {path} was unexpectedly modified.",
            )

    orig_qnames = {sym.qualified_name for sym in orig_parsed.symbols}
    new_symbols = [sym for sym in cand_parsed.symbols if sym.qualified_name not in orig_qnames]
    if not new_symbols:
        raise EditResolutionError(
            "invariant_violation",
            f"Structured edit did not introduce any new definition in {path}.",
        )
    for sym in new_symbols:
        if sym.kind not in {"function", "class"}:
            raise EditResolutionError(
                "invariant_violation",
                f"New symbol '{sym.qualified_name}' in {path} is '{sym.kind}', not a module-level definition.",
            )
        if sym.line_start <= cand_anchor.line_end:
            raise EditResolutionError(
                "invariant_violation",
                f"New symbol '{sym.qualified_name}' in {path} did not appear after '{anchor.qualified_name}'.",
            )


def _apply_add_definition_to_text(
    original_text: str,
    edit: AddDefinitionEdit,
    norm_path: str,
) -> str:
    newline, had_trailing_newline = _detect_line_ending(original_text, context=norm_path)
    code_lines = validate_definition_code(edit.code, newline=newline)
    anchor, _ = _resolve_module_anchor(original_text, norm_path, edit.anchor_symbol)

    orig_lines = original_text.splitlines(keepends=True)
    insert_idx = anchor.line_end
    prefix_lines = list(orig_lines[:insert_idx])
    if prefix_lines and not prefix_lines[-1].endswith(("\n", "\r\n")):
        prefix_lines[-1] = f"{prefix_lines[-1]}{newline}"
    suffix_lines = list(orig_lines[insert_idx:])

    extra_after: list[str] = []
    if suffix_lines:
        leading_blanks = 0
        for line in suffix_lines:
            if line.strip() == "":
                leading_blanks += 1
            else:
                break
        has_following_code = leading_blanks < len(suffix_lines)
        if has_following_code and leading_blanks < 2:
            extra_after = [newline] * (2 - leading_blanks)
    elif not had_trailing_newline and code_lines:
        code_lines[-1] = code_lines[-1].removesuffix(newline)

    candidate_text = "".join([*prefix_lines, newline, newline, *code_lines, *extra_after, *suffix_lines])
    _verify_preservation_invariants(original_text, candidate_text, norm_path, anchor)
    return candidate_text


def _build_git_unified_diff(original_text: str, candidate_text: str, norm_path: str) -> str:
    orig_lines = original_text.splitlines(keepends=True)
    cand_lines = candidate_text.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            orig_lines,
            cand_lines,
            fromfile=f"a/{norm_path}",
            tofile=f"b/{norm_path}",
            n=3,
        )
    )
    if not diff_lines:
        raise EditResolutionError("invariant_violation", f"Resolved edit produced an empty diff for {norm_path}.")
    unified_diff = f"diff --git a/{norm_path} b/{norm_path}\n" + "".join(diff_lines)
    if not unified_diff.endswith("\n"):
        unified_diff += "\n"

    sections = _parse_diff_sections(unified_diff)
    if len(sections) != 1:
        raise EditResolutionError("invariant_violation", f"Generated diff for {norm_path} did not parse cleanly.")
    reconstructed, _, err = _apply_hunks_in_memory(original_text, sections[0])
    if err is not None or reconstructed != candidate_text:
        raise EditResolutionError(
            "invariant_violation",
            f"Generated diff round-trip reconstruction mismatch for {norm_path}.",
        )
    return unified_diff


def resolve_add_definition_edit(
    edit: AddDefinitionEdit,
    plan: FixPlan,
    repository_id: str,
    commit_sha: str,
    source_provider: SourceWindowProvider,
) -> ResolvedEditResult:
    """Resolve one add_definition edit against the pinned commit source and render a verified unified diff."""
    norm_path = normalize_patch_path(edit.path)
    if not norm_path.endswith(".py"):
        raise EditResolutionError("invalid_edit_path", f"Structured edit path '{norm_path}' must be a Python file.")
    allowed_paths = {normalize_patch_path(change.path) for change in plan.changes}
    if norm_path not in allowed_paths:
        raise EditResolutionError(
            "ungrounded_edit_path",
            f"Structured edit path '{norm_path}' is not authorized by the FixPlan.",
        )

    try:
        original_text = source_provider.read_file(repository_id, commit_sha, norm_path)
    except SourceWindowError as error:
        raise EditResolutionError("source_unavailable", f"Unable to read {norm_path} at pinned commit: {error}") from error
    if original_text is None:
        raise EditResolutionError("source_unavailable", f"Target file {norm_path} is unavailable at pinned commit.")

    candidate_text = _apply_add_definition_to_text(original_text, edit, norm_path)
    unified_diff = _build_git_unified_diff(original_text, candidate_text, norm_path)
    return ResolvedEditResult(
        path=norm_path,
        original_text=original_text,
        candidate_text=candidate_text,
        unified_diff=unified_diff,
    )


def resolve_candidate_edits(
    candidate_edits: CandidateEdits,
    plan: FixPlan,
    repository_id: str,
    commit_sha: str,
    source_provider: SourceWindowProvider,
) -> str:
    """Resolve all structured edits in CandidateEdits and return a combined verified Git unified diff."""
    allowed_paths = {normalize_patch_path(change.path) for change in plan.changes}
    original_by_path: dict[str, str] = {}
    current_by_path: dict[str, str] = {}

    for edit in candidate_edits.edits:
        norm_path = normalize_patch_path(edit.path)
        if not norm_path.endswith(".py"):
            raise EditResolutionError("invalid_edit_path", f"Structured edit path '{norm_path}' must be a Python file.")
        if norm_path not in allowed_paths:
            raise EditResolutionError(
                "ungrounded_edit_path",
                f"Structured edit path '{norm_path}' is not authorized by the FixPlan.",
            )
        if norm_path not in original_by_path:
            try:
                original_text = source_provider.read_file(repository_id, commit_sha, norm_path)
            except SourceWindowError as error:
                raise EditResolutionError(
                    "source_unavailable",
                    f"Unable to read {norm_path} at pinned commit: {error}",
                ) from error
            if original_text is None:
                raise EditResolutionError("source_unavailable", f"Target file {norm_path} is unavailable at pinned commit.")
            original_by_path[norm_path] = original_text
            current_by_path[norm_path] = original_text

        current_by_path[norm_path] = _apply_add_definition_to_text(current_by_path[norm_path], edit, norm_path)

    diff_parts = [
        _build_git_unified_diff(original_by_path[path], current_by_path[path], path)
        for path in original_by_path
    ]
    return "".join(diff_parts)
