from __future__ import annotations

import os
from pathlib import Path

from app.core.config import FileSelectionSettings
from app.ingestion.selection import PythonFileSelector


def write(root: Path, relative: str, contents: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")
    return path


def test_selects_python_and_records_exclusions(tmp_path: Path) -> None:
    write(tmp_path, "app/main.py", "print('ok')")
    write(tmp_path, "ignored.py", "x = 1")
    write(tmp_path, "node_modules/vendor.py", "x = 1")
    write(tmp_path, "generated_pb2.py", "x = 1")
    write(tmp_path, "large.py", "x" * 30)
    write(tmp_path, "notes.txt", "not python")
    write(tmp_path, ".gitignore", "ignored.py\n")

    result = PythonFileSelector(FileSelectionSettings(max_file_size_bytes=20)).select(tmp_path)

    assert [item.relative_path.as_posix() for item in result.files] == ["app/main.py"]
    reasons = {(item.relative_path.as_posix(), item.reason) for item in result.issues}
    assert ("ignored.py", "ignored by .gitignore") in reasons
    assert ("node_modules", "excluded directory") in reasons
    assert ("generated_pb2.py", "generated source file") in reasons
    assert ("large.py", "source file exceeds configured size limit") in reasons


def test_skips_unreadable_python_file(tmp_path: Path) -> None:
    unreadable = write(tmp_path, "private.py", "x = 1")
    os.chmod(unreadable, 0o000)
    try:
        result = PythonFileSelector().select(tmp_path)
    finally:
        os.chmod(unreadable, 0o600)

    assert result.files == ()
    assert result.issues[0].reason == "unreadable source file"


def test_handles_nested_gitignore_negation_symlinks_and_appledouble(tmp_path: Path) -> None:
    write(tmp_path, ".gitignore", "*.py\n!important.py\n!target/inside.py\n")
    write(tmp_path, "important.py", "x = 1")
    write(tmp_path, "ignored.py", "x = 1")
    write(tmp_path, "package/.gitignore", "*.py\n!keep.py\n")
    write(tmp_path, "package/keep.py", "x = 1")
    write(tmp_path, "package/drop.py", "x = 1")
    write(tmp_path, "._metadata.py", "not Python source")
    write(tmp_path, "target/inside.py", "x = 1")
    (tmp_path / "linked-directory").symlink_to(tmp_path / "target", target_is_directory=True)

    result = PythonFileSelector().select(tmp_path)

    assert [item.relative_path.as_posix() for item in result.files] == ["important.py", "package/keep.py", "target/inside.py"]
    reasons = {(item.relative_path.as_posix(), item.reason) for item in result.issues}
    assert ("ignored.py", "ignored by .gitignore") in reasons
    assert ("package/drop.py", "ignored by .gitignore") in reasons
    assert ("._metadata.py", "AppleDouble metadata file") in reasons
    assert ("linked-directory", "symlinked directory") in reasons


def test_invalid_utf8_gitignore_is_reported_without_stopping_selection(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_bytes(b"\xff\xfe")
    write(tmp_path, "available.py", "x = 1")

    result = PythonFileSelector().select(tmp_path)

    assert [item.relative_path.as_posix() for item in result.files] == ["available.py"]
    assert (Path(".gitignore"), "invalid UTF-8 .gitignore") in {
        (item.relative_path, item.reason) for item in result.issues
    }
