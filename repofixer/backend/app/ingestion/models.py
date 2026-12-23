"""Typed contracts for repository ingestion and file selection."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RepositoryRequest(BaseModel):
    """A public GitHub target and an optional branch or commit selection."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    repository_url: str
    branch: str | None = None
    commit: str | None = None

    @model_validator(mode="after")
    def only_one_revision_selector(self) -> "RepositoryRequest":
        if self.branch and self.commit:
            raise ValueError("select either branch or commit, not both")
        for value in (self.branch, self.commit):
            if value and (value.startswith("-") or any(char.isspace() for char in value)):
                raise ValueError("branch and commit selectors cannot start with '-' or contain whitespace")
        return self


class IngestionRecord(BaseModel):
    """Metadata recorded for one isolated repository acquisition."""

    model_config = ConfigDict(frozen=True)

    repository_url: str
    resolved_commit_sha: str
    branch: str | None
    workspace_path: Path
    operation_id: UUID


class SelectedSourceFile(BaseModel):
    """A Python file selected for parsing, relative to repository root."""

    model_config = ConfigDict(frozen=True)

    relative_path: Path
    size_bytes: int = Field(ge=0)


class FileSelectionIssue(BaseModel):
    """A skipped source candidate and the deterministic reason it was skipped."""

    model_config = ConfigDict(frozen=True)

    relative_path: Path
    reason: str


class FileSelectionResult(BaseModel):
    """Selected Python files plus visible exclusions and read failures."""

    model_config = ConfigDict(frozen=True)

    files: tuple[SelectedSourceFile, ...]
    issues: tuple[FileSelectionIssue, ...]
