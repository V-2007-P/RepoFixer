"""Deterministic, non-applying unified-diff safety validation."""
from __future__ import annotations
import re
from pathlib import PurePosixPath
from app.agents.models import PatchValidation

_DIFF = re.compile(r"^diff --git a/(.+) b/(.+)$")
_HUNK = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?P<suffix> .*)?$"
)
_SENSITIVE = {".env", ".env.local", "id_rsa", "credentials.json"}


def normalize_patch_path(path: str) -> str:
    """Normalize a relative POSIX path without resolving symlinks."""
    return PurePosixPath(path).as_posix()


_PROHIBITED_NEW_DIRS = frozenset({".git", ".github", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", "site-packages"})


def is_approved_new_test_path(path: str) -> bool:
    """Allow new Python test files only inside a repository's tests/ directory."""
    if not path or "\\" in path or "\x00" in path:
        return False
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts:
        return False
    norm = pure.as_posix()
    norm_pure = PurePosixPath(norm)
    return (
        len(norm_pure.parts) >= 2
        and norm_pure.parts[0] == "tests"
        and norm_pure.suffix == ".py"
        and not norm_pure.name.startswith(".")
        and ".git" not in {part.lower() for part in norm_pure.parts}
    )


def is_approved_new_source_path(path: str) -> bool:
    """Allow safe new Python source modules outside tests/, blocking traversal, hidden, and sensitive paths."""
    if not path or path != path.strip() or "\\" in path or "\x00" in path or any(ch.isspace() for ch in path):
        return False
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts:
        return False
    norm = pure.as_posix()
    norm_pure = PurePosixPath(norm)
    if not norm_pure.parts or norm_pure.parts[0] == "tests":
        return False
    lower_parts = {part.lower() for part in norm_pure.parts}
    if lower_parts & _PROHIBITED_NEW_DIRS:
        return False
    if any(not part or part == "." or part.startswith(".") for part in norm_pure.parts):
        return False
    lower_name = norm_pure.name.lower()
    if lower_name in _SENSITIVE or lower_name.startswith(".env"):
        return False
    return norm_pure.suffix == ".py"


def normalize_patch_hunk_counts(diff: str) -> str:
    """Deterministically recalculate unified-diff hunk header counts from valid hunk-body lines.

    Preserves hunk start positions (old_start, new_start), optional trailing @@ suffix,
    line endings, and all hunk-body lines. Leaves the diff unchanged if any header,
    file section, hunk header, or hunk-body line prefix is malformed, truncated, or
    unsupported so strict validation rejects it.
    """
    if not diff.strip() or "GIT binary patch" in diff or "Binary files " in diff:
        return diff

    lines = diff.splitlines(keepends=True)
    out: list[str] = []
    index = 0
    while index < len(lines):
        raw_line = lines[index]
        stripped = raw_line.rstrip("\r\n")
        match = _DIFF.match(stripped)
        if not match:
            return diff
        _, after = match.groups()
        path = after
        out.append(raw_line)
        index += 1

        new_file_mode: str | None = None
        while index < len(lines) and not lines[index].startswith(("--- ", "diff --git ")):
            header_raw = lines[index]
            header_line = header_raw.rstrip("\r\n")
            if header_line.startswith(("rename from ", "rename to ", "copy from ", "copy to ", "deleted file mode ")):
                return diff
            if header_line.startswith(("new file mode ", "old mode ", "new mode ")):
                mode_val = header_line.split()[-1] if header_line.split() else ""
                if mode_val == "120000":
                    return diff
                if header_line.startswith("new file mode "):
                    new_file_mode = mode_val
                    if mode_val != "100644":
                        return diff
            elif not header_line.startswith("index "):
                return diff
            out.append(header_raw)
            index += 1

        if index + 1 >= len(lines):
            return diff

        minus_raw = lines[index]
        plus_raw = lines[index + 1]
        minus_line = minus_raw.rstrip("\r\n")
        plus_line = plus_raw.rstrip("\r\n")
        if plus_line == "+++ /dev/null":
            return diff
        is_new_file = minus_line == "--- /dev/null" and plus_line == f"+++ b/{path}"
        is_modified_file = minus_line == f"--- a/{path}" and plus_line == f"+++ b/{path}"
        if not (is_new_file or is_modified_file):
            return diff
        if is_new_file and new_file_mode is not None and new_file_mode != "100644":
            return diff

        out.append(minus_raw)
        out.append(plus_raw)
        index += 2

        hunk_found = False
        while index < len(lines) and not lines[index].startswith("diff --git "):
            hunk_raw = lines[index]
            hunk_stripped = hunk_raw.rstrip("\r\n")
            hunk_ending = hunk_raw[len(hunk_stripped):]
            if not hunk_stripped.startswith("@@ "):
                return diff
            hunk = _HUNK.fullmatch(hunk_stripped)
            if not hunk:
                return diff
            hunk_found = True

            body_start = index + 1
            body_end = body_start
            context_count = added_count = removed_count = 0
            while body_end < len(lines) and not lines[body_end].startswith(("diff --git ", "@@ ")):
                body_line = lines[body_end].rstrip("\r\n")
                if body_line.startswith("-"):
                    removed_count += 1
                elif body_line.startswith("+"):
                    added_count += 1
                elif body_line.startswith(" "):
                    context_count += 1
                elif not body_line.startswith("\\"):
                    return diff
                body_end += 1

            actual_old = context_count + removed_count
            actual_new = context_count + added_count
            if body_end == body_start or (actual_old == 0 and actual_new == 0):
                return diff

            old_start = hunk.group("old_start")
            new_start = hunk.group("new_start")
            suffix = hunk.group("suffix") or ""
            expected_old = int(hunk.group("old_count") or 1)
            expected_new = int(hunk.group("new_count") or 1)
            if actual_old != expected_old or actual_new != expected_new:
                out.append(f"@@ -{old_start},{actual_old} +{new_start},{actual_new} @@{suffix}{hunk_ending}")
            else:
                out.append(hunk_raw)
            out.extend(lines[body_start:body_end])
            index = body_end

        if not hunk_found:
            return diff

    return "".join(out)


def validate_patch(
    diff: str,
    allowed_paths: set[str],
    max_bytes: int = 200_000,
    max_files: int = 20,
    *,
    allowed_new_test_paths: set[str] | None = None,
    allowed_new_source_paths: set[str] | None = None,
) -> PatchValidation:
    errors: list[str] = []
    diagnostics: list[str] = []
    paths: list[str] = []
    normalized_allowed = {normalize_patch_path(p) for p in allowed_paths}
    normalized_new_tests = {normalize_patch_path(p) for p in (allowed_new_test_paths or set())}
    normalized_new_sources = {normalize_patch_path(p) for p in (allowed_new_source_paths or set())}

    if not diff.strip():
        return PatchValidation(valid=False, errors=("patch is empty",))
    if len(diff.encode()) > max_bytes:
        return PatchValidation(valid=False, errors=("patch exceeds size limit",))
    if not diff.endswith("\n"):
        errors.append("patch is missing trailing newline")
    if "GIT binary patch" in diff or "Binary files " in diff:
        errors.append("binary patches are not supported")

    lines = diff.splitlines()
    index = 0
    while index < len(lines):
        match = _DIFF.match(lines[index])
        if not match:
            errors.append("malformed unified diff header")
            break
        before, after = match.groups()
        if before != after:
            errors.append("renames are not supported")
        path = after
        norm_path = normalize_patch_path(path)
        paths.append(path)
        index += 1

        new_file_mode: str | None = None
        section_aborted = False
        while index < len(lines) and not lines[index].startswith(("--- ", "diff --git ")):
            header_line = lines[index]
            if header_line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
                errors.append("renames and copies are not supported")
                section_aborted = True
                break
            if header_line.startswith("deleted file mode "):
                errors.append("file deletions are not supported")
                section_aborted = True
                break
            if header_line.startswith(("new file mode ", "old mode ", "new mode ")):
                mode_val = header_line.split()[-1] if header_line.split() else ""
                if mode_val == "120000":
                    errors.append("symlinks are not supported")
                    section_aborted = True
                    break
                if header_line.startswith("new file mode "):
                    new_file_mode = mode_val
                    if mode_val != "100644":
                        errors.append("unsupported new file mode")
                        section_aborted = True
                        break
            elif header_line.startswith("index "):
                pass
            else:
                errors.append("malformed file section")
                section_aborted = True
                break
            index += 1
        if section_aborted:
            break

        if index + 1 >= len(lines):
            errors.append("malformed file section")
            break

        minus_line = lines[index]
        plus_line = lines[index + 1]
        if plus_line == "+++ /dev/null":
            errors.append("file deletions are not supported")
            break

        is_new_file = minus_line == "--- /dev/null" and plus_line == f"+++ b/{path}"
        is_modified_file = minus_line == f"--- a/{path}" and plus_line == f"+++ b/{path}"
        if not (is_new_file or is_modified_file):
            errors.append("malformed file section")
            break
        if is_new_file:
            if new_file_mode is not None and new_file_mode != "100644":
                errors.append("unsupported new file mode")
            allowed_test = norm_path in normalized_new_tests and is_approved_new_test_path(norm_path)
            allowed_source = norm_path in normalized_new_sources and is_approved_new_source_path(norm_path)
            if not (allowed_test or allowed_source):
                errors.append("new files are only allowed inside approved tests/ directories")

        index += 2
        hunk_found = False
        while index < len(lines) and not lines[index].startswith("diff --git "):
            if lines[index].startswith("@@ "):
                hunk_found = True
                hunk_header = lines[index]
                hunk = _HUNK.fullmatch(hunk_header)
                if not hunk:
                    errors.append("malformed patch hunk")
                    index += 1
                    continue
                old_start = hunk.group("old_start")
                new_start = hunk.group("new_start")
                expected_old = int(hunk.group("old_count") or 1)
                expected_new = int(hunk.group("new_count") or 1)
                context_count = added_count = removed_count = 0
                index += 1
                malformed_line = False
                while index < len(lines) and not lines[index].startswith(("diff --git ", "@@ ")):
                    line = lines[index]
                    if line.startswith("-"):
                        removed_count += 1
                    elif line.startswith("+"):
                        added_count += 1
                    elif line.startswith(" "):
                        context_count += 1
                    elif not line.startswith("\\"):
                        errors.append("malformed patch line")
                        malformed_line = True
                        break
                    index += 1
                if malformed_line:
                    section_aborted = True
                    break
                actual_old = context_count + removed_count
                actual_new = context_count + added_count
                if actual_old != expected_old or actual_new != expected_new:
                    errors.append("patch hunk line counts do not match header")
                    diagnostics.append(
                        f"Hunk count mismatch in {path} at '{hunk_header}': "
                        f"expected old={expected_old}, new={expected_new}, "
                        f"but found actual old={actual_old} (context={context_count} + removed={removed_count}) "
                        f"and actual new={actual_new} (context={context_count} + added={added_count}). "
                        f"Update the hunk header to '@@ -{old_start},{actual_old} +{new_start},{actual_new} @@' "
                        f"using old_count = context lines + removed lines and new_count = context lines + added lines."
                    )
                continue
            errors.append("malformed patch line")
            section_aborted = True
            break
        if section_aborted:
            break
        if not hunk_found:
            errors.append("missing patch hunk")

    if len(paths) > max_files:
        errors.append("patch changes too many files")
    norm_paths = [normalize_patch_path(p) for p in paths]
    if len(norm_paths) != len(set(norm_paths)):
        errors.append("duplicate file sections")

    for path, norm_path in zip(paths, norm_paths):
        pure = PurePosixPath(path)
        lower_parts = {part.lower() for part in pure.parts}
        lower_name = pure.name.lower()
        if pure.is_absolute() or "\\" in path or "\x00" in path or ".." in pure.parts or ".git" in lower_parts:
            errors.append("unsafe patch path")
        if lower_name in _SENSITIVE or lower_name.startswith(".env.") or pure.suffix.lower() in {".pem", ".key", ".p12"}:
            errors.append("sensitive file modification")
        if norm_path not in normalized_allowed:
            errors.append("patch path is not grounded in the fix plan")

    return PatchValidation(
        valid=not errors,
        errors=tuple(dict.fromkeys(errors)),
        changed_paths=tuple(paths),
        diagnostics=tuple(dict.fromkeys(diagnostics)),
    )
