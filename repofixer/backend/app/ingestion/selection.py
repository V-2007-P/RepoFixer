"""Deterministic, visible Python source-file discovery."""

from __future__ import annotations

import fnmatch
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from app.core.config import FileSelectionSettings
from app.ingestion.models import FileSelectionIssue, FileSelectionResult, SelectedSourceFile

_EXCLUDED_DIRECTORIES = frozenset({".git", "node_modules", ".venv", "venv", "build", "dist", ".tox", ".mypy_cache", ".pytest_cache", "__pycache__"})
_GENERATED_PATTERNS = ("*_generated.py", "*_pb2.py", "*_pb2_grpc.py")


@dataclass(frozen=True, slots=True)
class _IgnoreRule:
    base: Path
    pattern: str
    negated: bool
    directory_only: bool


class PythonFileSelector:
    """Find readable Python files while recording every source-file exclusion."""

    def __init__(
        self,
        settings: FileSelectionSettings | None = None,
        *,
        suffixes: tuple[str, ...] = (".py",),
    ) -> None:
        self._settings = settings or FileSelectionSettings()
        self._suffixes = tuple(s.lower() for s in suffixes)

    def select(self, repository_root: Path) -> FileSelectionResult:
        root = repository_root.resolve()
        files: list[SelectedSourceFile] = []
        issues: list[FileSelectionIssue] = []
        rules_by_directory: dict[Path, list[_IgnoreRule]] = {
            Path("."): self._read_gitignore(root, Path("."), issues)
        }

        def rules_for(relative_directory: Path) -> list[_IgnoreRule]:
            active_rules: list[_IgnoreRule] = []
            current_relative = Path(".")
            active_rules.extend(rules_by_directory[current_relative])
            for part in relative_directory.parts:
                if part == ".":
                    continue
                current_relative /= part
                if current_relative not in rules_by_directory:
                    rules_by_directory[current_relative] = self._read_gitignore(
                        root / current_relative, current_relative, issues
                    )
                active_rules.extend(rules_by_directory[current_relative])
            return active_rules

        def on_walk_error(error: OSError) -> None:
            filename = Path(error.filename or ".")
            try:
                relative = filename.relative_to(root)
            except ValueError:
                relative = Path(".")
            issues.append(FileSelectionIssue(relative_path=relative, reason="unreadable directory"))

        for directory, directories, filenames in os.walk(root, topdown=True, followlinks=False, onerror=on_walk_error):
            current = Path(directory)
            current_relative = current.relative_to(root)
            ignore_rules = rules_for(current_relative)
            retained_directories: list[str] = []
            for name in sorted(directories):
                relative = (current / name).relative_to(root)
                child_path = current / name
                if child_path.is_symlink():
                    issues.append(FileSelectionIssue(relative_path=relative, reason="symlinked directory"))
                elif name in _EXCLUDED_DIRECTORIES or self._is_ignored(relative, True, ignore_rules):
                    issues.append(FileSelectionIssue(relative_path=relative, reason="excluded directory"))
                else:
                    retained_directories.append(name)
            directories[:] = retained_directories

            for name in sorted(filenames):
                path = current / name
                relative = path.relative_to(root)
                if path.suffix.lower() not in self._suffixes:
                    continue
                if name.startswith("._"):
                    issues.append(FileSelectionIssue(relative_path=relative, reason="AppleDouble metadata file"))
                    continue
                if path.is_symlink():
                    issues.append(FileSelectionIssue(relative_path=relative, reason="symlinked source file"))
                    continue
                if self._is_ignored(relative, False, ignore_rules):
                    issues.append(FileSelectionIssue(relative_path=relative, reason="ignored by .gitignore"))
                    continue
                if any(fnmatch.fnmatch(name, pattern) for pattern in _GENERATED_PATTERNS):
                    issues.append(FileSelectionIssue(relative_path=relative, reason="generated source file"))
                    continue
                try:
                    file_stat = path.stat()
                except OSError:
                    issues.append(FileSelectionIssue(relative_path=relative, reason="unreadable source file"))
                    continue
                if not file_stat.st_mode & (stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH):
                    issues.append(FileSelectionIssue(relative_path=relative, reason="unreadable source file"))
                    continue
                if file_stat.st_size > self._settings.max_file_size_bytes:
                    issues.append(FileSelectionIssue(relative_path=relative, reason="source file exceeds configured size limit"))
                    continue
                files.append(SelectedSourceFile(relative_path=relative, size_bytes=file_stat.st_size))
        return FileSelectionResult(files=tuple(files), issues=tuple(issues))

    @staticmethod
    def _read_gitignore(directory: Path, relative_directory: Path, issues: list[FileSelectionIssue]) -> list[_IgnoreRule]:
        gitignore = directory / ".gitignore"
        if not gitignore.exists():
            return []
        try:
            lines = gitignore.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            issues.append(FileSelectionIssue(relative_path=relative_directory / ".gitignore", reason="invalid UTF-8 .gitignore"))
            return []
        except OSError:
            issues.append(FileSelectionIssue(relative_path=relative_directory / ".gitignore", reason="unreadable .gitignore"))
            return []
        rules: list[_IgnoreRule] = []
        for raw_line in lines:
            if not raw_line or raw_line.lstrip().startswith("#"):
                continue
            negated = raw_line.startswith("!") and not raw_line.startswith("\\!")
            pattern = raw_line[1:] if negated else raw_line
            if not pattern:
                continue
            directory_only = pattern.endswith("/")
            rules.append(
                _IgnoreRule(
                    base=relative_directory,
                    pattern=pattern.rstrip("/").lstrip("/"),
                    negated=negated,
                    directory_only=directory_only,
                )
            )
        return rules

    @staticmethod
    def _is_ignored(relative: Path, is_directory: bool, rules: list[_IgnoreRule]) -> bool:
        ignored = False
        for rule in rules:
            try:
                local_path = relative.relative_to(rule.base)
            except ValueError:
                continue
            if rule.directory_only and not is_directory:
                continue
            local_posix = local_path.as_posix()
            if "/" in rule.pattern:
                matched = fnmatch.fnmatchcase(local_posix, rule.pattern)
            else:
                matched = fnmatch.fnmatchcase(local_path.name, rule.pattern)
            if matched:
                ignored = not rule.negated
        return ignored
