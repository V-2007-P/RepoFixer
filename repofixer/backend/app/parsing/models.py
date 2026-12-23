"""Typed results produced by the Python AST parser."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class ImportedName(BaseModel):
    """A name imported by a statement, including an optional local alias."""

    model_config = ConfigDict(frozen=True)

    name: str
    alias: str | None


class ImportStatement(BaseModel):
    model_config = ConfigDict(frozen=True)

    module: str | None
    names: tuple[ImportedName, ...]
    line_start: int
    line_end: int


class CodeSymbol(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["function", "class", "method", "nested_function", "nested_class"]
    name: str
    qualified_name: str
    line_start: int
    line_end: int
    source: str
    docstring: str | None
    is_async: bool
    parent_module: str
    parent_class: str | None


class PythonModuleResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    relative_path: str
    module_name: str
    docstring: str | None
    imports: tuple[ImportStatement, ...]
    symbols: tuple[CodeSymbol, ...]
    error: str | None = None
