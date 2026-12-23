"""Tests for cross-platform REPOFIXER_STATE_DIR and REPOFIXER_WORK_DIR configuration."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from app.core.config import (
    ApprovalSettings,
    DependencyProvisioningSettings,
    ExecutionSettings,
    GitHubSettings,
    IngestionSettings,
    resolve_state_dir,
    resolve_work_dir,
)


def test_platform_defaults_for_macos_and_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REPOFIXER_STATE_DIR", raising=False)
    monkeypatch.delenv("REPOFIXER_WORK_DIR", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)

    assert resolve_state_dir("darwin") == Path.home() / "Library" / "Application Support" / "repofixer"
    assert resolve_work_dir("darwin") == Path("/private/tmp")

    assert resolve_state_dir("linux") == Path.home() / ".local" / "state" / "repofixer"
    assert resolve_work_dir("linux") == Path(tempfile.gettempdir())

    monkeypatch.setenv("XDG_STATE_HOME", "/var/lib/xdg-state")
    assert resolve_state_dir("linux") == Path("/var/lib/xdg-state/repofixer")


def test_env_overrides_apply_across_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Place state_dir under a non-temp path using HOME/Library/Application Support if tmp_path is under /tmp
    state_dir = Path.home() / "Library" / "Application Support" / f"repofixer-test-{tmp_path.name}"
    work_dir = Path("/private/tmp") / f"repofixer-work-{tmp_path.name}"
    monkeypatch.setenv("REPOFIXER_STATE_DIR", str(state_dir))
    monkeypatch.setenv("REPOFIXER_WORK_DIR", str(work_dir))

    approval = ApprovalSettings()
    assert approval.db_path == state_dir.resolve() / "repofixer.db"

    ingestion = IngestionSettings()
    assert ingestion.workspace_root == (work_dir / "repofixer-ingestion").resolve()
    assert ingestion.mirror_root == (state_dir / "git-mirrors").resolve()

    execution = ExecutionSettings()
    assert execution.workspace_root == (work_dir / "repofixer-execution").resolve()

    provisioning = DependencyProvisioningSettings()
    assert provisioning.cache_root == (work_dir / "repofixer-env-cache").resolve()

    github = GitHubSettings()
    assert github.publication_root == (work_dir / "repofixer-publication").resolve()


def test_env_dir_security_rejections(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for bad_state in (
        "relative/state",
        "/var/lib/../escape",
        "/Volumes/ExternalSSD/state",
        "/tmp/repofixer-state",
        "/private/tmp/repofixer-state",
    ):
        monkeypatch.setenv("REPOFIXER_STATE_DIR", bad_state)
        with pytest.raises(ValueError):
            resolve_state_dir("linux")

    symlink_path = tmp_path / "sym_dir"
    target_dir = tmp_path / "real_dir"
    target_dir.mkdir()
    symlink_path.symlink_to(target_dir)
    monkeypatch.setenv("REPOFIXER_STATE_DIR", str(symlink_path))
    with pytest.raises(ValueError, match="symlink"):
        resolve_state_dir("linux")

    monkeypatch.delenv("REPOFIXER_STATE_DIR", raising=False)
    for bad_work in (
        "relative/work",
        "/tmp/../escape",
        "/Volumes/ExternalSSD/work",
        str(symlink_path),
    ):
        monkeypatch.setenv("REPOFIXER_WORK_DIR", bad_work)
        with pytest.raises(ValueError):
            resolve_work_dir("linux")
