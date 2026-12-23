from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.core.config import INTERNAL_WORKSPACE_BASE, IngestionSettings
from app.core.errors import InvalidRepositoryUrlError, RepositoryAcquisitionError, WorkspaceSafetyError
from app.ingestion.git_client import GitCloneResult
from app.ingestion.models import IngestionRecord, RepositoryRequest
from app.ingestion.service import RepositoryIngestionService, validate_public_github_url


@pytest.fixture
def workspace_root() -> Path:
    root = INTERNAL_WORKSPACE_BASE / f"test-{uuid4()}"
    yield root
    shutil.rmtree(root, ignore_errors=True)


@dataclass
class RecordingGitClient:
    fail: bool = False
    calls: list[tuple[str, Path, str | None]] | None = None

    def __post_init__(self) -> None:
        self.calls = []

    def clone(self, repository_url: str, destination: Path, revision: str | None) -> GitCloneResult:
        assert self.calls is not None
        self.calls.append((repository_url, destination, revision))
        if self.fail:
            raise RepositoryAcquisitionError("repository acquisition failed")
        (destination / "README.md").write_text("fixture", encoding="utf-8")
        return GitCloneResult(resolved_commit_sha="a" * 40, branch="main")


def test_default_workspace_is_under_approved_internal_base() -> None:
    settings = IngestionSettings()
    assert settings.workspace_root == INTERNAL_WORKSPACE_BASE.resolve()
    assert settings.workspace_root.is_relative_to(INTERNAL_WORKSPACE_BASE.resolve())


def test_rejects_external_and_symlinked_workspace_roots() -> None:
    with pytest.raises(ValidationError, match="approved internal workspace base"):
        IngestionSettings(workspace_root=Path("/Volumes/Untitled/tryAI/workspaces"))
    with pytest.raises(ValidationError, match="absolute"):
        IngestionSettings(workspace_root=Path("relative-workspaces"))

    link_parent = INTERNAL_WORKSPACE_BASE / f"test-link-{uuid4()}"
    link_parent.mkdir(parents=True)
    link = link_parent / "outside"
    link.symlink_to("/Volumes/Untitled/tryAI", target_is_directory=True)
    try:
        with pytest.raises(ValidationError, match="approved internal workspace base"):
            IngestionSettings(workspace_root=link)
    finally:
        shutil.rmtree(link_parent, ignore_errors=True)


def test_ingests_public_repository_into_isolated_workspace(workspace_root: Path) -> None:
    client = RecordingGitClient()
    service = RepositoryIngestionService(IngestionSettings(workspace_root=workspace_root), client)

    first = service.ingest(RepositoryRequest(repository_url="https://github.com/acme/example"))
    second = service.ingest(RepositoryRequest(repository_url="https://github.com/acme/example.git", branch="release/v1"))

    assert first.repository_url == "https://github.com/acme/example.git"
    assert first.resolved_commit_sha == "a" * 40
    assert first.branch == "main"
    assert first.workspace_path != second.workspace_path
    assert first.workspace_path.parent == workspace_root
    assert client.calls and client.calls[1][2] == "release/v1"


@pytest.mark.parametrize(
    "url",
    [
        "git@github.com:acme/example.git",
        "file:///tmp/example",
        "https://github.com/acme/example?access=redacted",
        "https://token@github.com/acme/example",
        "https://github.com/acme",
        "https://github.com/../example",
        "/tmp/example",
    ],
)
def test_rejects_invalid_or_credentialed_repository_urls(url: str) -> None:
    with pytest.raises(InvalidRepositoryUrlError):
        validate_public_github_url(url)


def test_git_failure_is_safe_and_cleans_workspace(workspace_root: Path) -> None:
    service = RepositoryIngestionService(IngestionSettings(workspace_root=workspace_root), RecordingGitClient(fail=True))

    with pytest.raises(RepositoryAcquisitionError, match="repository acquisition failed"):
        service.ingest(RepositoryRequest(repository_url="https://github.com/acme/example"))

    assert list(workspace_root.iterdir()) == []


def test_cleanup_rejects_unowned_and_forged_records(workspace_root: Path) -> None:
    service = RepositoryIngestionService(IngestionSettings(workspace_root=workspace_root), RecordingGitClient())
    record = service.ingest(RepositoryRequest(repository_url="https://github.com/acme/example", commit="abc123"))
    assert record.branch is None

    unowned = workspace_root / "repo-unowned"
    unowned.mkdir()
    forged = IngestionRecord(
        repository_url=record.repository_url,
        resolved_commit_sha=record.resolved_commit_sha,
        branch=None,
        workspace_path=unowned,
        operation_id=uuid4(),
    )
    with pytest.raises(WorkspaceSafetyError, match="unowned"):
        service.cleanup(forged)
    assert unowned.exists()

    altered = record.model_copy(update={"workspace_path": unowned})
    with pytest.raises(WorkspaceSafetyError, match="does not match"):
        service.cleanup(altered)
    assert unowned.exists()


def test_cleanup_handles_symlink_replacement_and_is_idempotent(workspace_root: Path) -> None:
    target_dir = workspace_root.parent / "external-target"
    target_dir.mkdir(parents=True, exist_ok=True)
    sentinel = target_dir / "keep.txt"
    sentinel.write_text("preserve", encoding="utf-8")

    service = RepositoryIngestionService(IngestionSettings(workspace_root=workspace_root), RecordingGitClient())
    record = service.ingest(RepositoryRequest(repository_url="https://github.com/acme/example"))
    shutil.rmtree(record.workspace_path)
    record.workspace_path.symlink_to(target_dir, target_is_directory=True)

    service.cleanup(record)
    assert not record.workspace_path.exists()
    assert target_dir.exists()
    assert sentinel.read_text(encoding="utf-8") == "preserve"
    service.cleanup(record)


def test_clone_failure_retains_original_error_when_cleanup_fails(workspace_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = RepositoryIngestionService(IngestionSettings(workspace_root=workspace_root), RecordingGitClient(fail=True))

    def fail_cleanup(*_: object, **__: object) -> None:
        raise OSError("cleanup unavailable")

    monkeypatch.setattr("app.ingestion.service.shutil.rmtree", fail_cleanup)
    with pytest.raises(RepositoryAcquisitionError, match="repository acquisition failed") as raised:
        service.ingest(RepositoryRequest(repository_url="https://github.com/acme/example"))

    assert "temporary workspace cleanup failed" in "\n".join(raised.value.__notes__)
