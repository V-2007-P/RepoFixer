from __future__ import annotations

import os
import stat
from pathlib import Path

from app.ingestion.git_client import SubprocessGitClient


def test_real_subprocess_receives_allowlisted_git_environment(tmp_path: Path, monkeypatch) -> None:
    capture = tmp_path / "environment.txt"
    fake_git = tmp_path / "git"
    fake_git.write_text(
        "#!/bin/sh\n"
        f"/usr/bin/env >> '{capture}'\n"
        "case \"$3\" in\n"
        "  symbolic-ref) echo main ;;\n"
        "  rev-parse) echo 0123456789012345678901234567890123456789 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    fake_git.chmod(fake_git.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(tmp_path))
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_KEY_0",
        "GIT_CONFIG_VALUE_0",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_SSH_COMMAND",
    ):
        monkeypatch.setenv(name, "host-controlled")

    destination = tmp_path / "repository"
    destination.mkdir()
    result = SubprocessGitClient().clone("https://github.com/acme/example.git", destination, None)

    environments = capture.read_text(encoding="utf-8")
    assert result.branch == "main"
    assert result.resolved_commit_sha == "0123456789012345678901234567890123456789"
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_CONFIG_KEY_0",
        "GIT_CONFIG_VALUE_0",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_SSH_COMMAND",
    ):
        assert f"{name}=" not in environments
    assert "GIT_CONFIG_COUNT=0" in environments
    assert "GIT_TERMINAL_PROMPT=0" in environments
    assert "GIT_LFS_SKIP_SMUDGE=1" in environments
    assert f"TMPDIR={tmp_path}" in environments
    assert "GIT_CONFIG_GLOBAL=/dev/null" in environments
    assert "GIT_CONFIG_NOSYSTEM=1" in environments
    assert os.environ["GIT_DIR"] == "host-controlled"


def test_github_token_uses_ephemeral_askpass_for_github_https_only(tmp_path: Path, monkeypatch) -> None:
    capture = tmp_path / "env_gh.txt"
    fake_git = tmp_path / "git"
    fake_git.write_text(
        "#!/bin/sh\n"
        f"/usr/bin/env >> '{capture}'\n"
        "case \"$3\" in\n"
        "  symbolic-ref) echo main ;;\n"
        "  rev-parse) echo 0123456789012345678901234567890123456789 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    fake_git.chmod(fake_git.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_token_value")

    dest = tmp_path / "repo"
    dest.mkdir()
    SubprocessGitClient().clone("https://github.com/V-2007-P/repofixer-pr-test.git", dest, None)
    env_text = capture.read_text(encoding="utf-8")
    assert "GIT_ASKPASS=" in env_text
    assert "REPOFIXER_GIT_TOKEN=ghp_test_token_value" in env_text
    assert not list(tmp_path.glob(".repofixer-askpass-*.sh"))
