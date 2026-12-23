from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CodeChunk(BaseModel):
    model_config = ConfigDict(frozen=True)
    chunk_id: str
    repository_id: str
    commit_sha: str
    path: str
    language: str = "python"
    symbol_name: str
    symbol_type: str
    parent_symbol: str | None
    module_name: str
    line_start: int
    line_end: int
    content: str
    imports: tuple[str, ...] = ()
    docstring: str | None = None

    @model_validator(mode="after")
    def valid_source_range(self) -> "CodeChunk":
        if self.line_start < 1 or self.line_end < self.line_start:
            raise ValueError("chunk source range is invalid")
        if not self.repository_id or not self.commit_sha or not self.path or not self.content:
            raise ValueError("chunk identity and content must not be empty")
        return self

    @classmethod
    def build(cls, **data: Any) -> "CodeChunk":
        normalized_content = "\n".join(str(data["content"]).replace("\r\n", "\n").replace("\r", "\n").splitlines()).strip()
        identity = "\0".join(str(data[key]) for key in ("repository_id", "commit_sha", "path", "symbol_name", "line_start", "line_end")) + "\0" + normalized_content
        return cls(chunk_id=sha256(identity.encode()).hexdigest(), **data)


class RetrievalHit(BaseModel):
    model_config = ConfigDict(frozen=True)
    chunk: CodeChunk
    score: float
    source: Literal["dense", "lexical", "hybrid", "reranked"]
    rank: int
    source_scores: dict[str, float] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EmbeddingRequest:
    model: str
    dimensions: int
    text: str
