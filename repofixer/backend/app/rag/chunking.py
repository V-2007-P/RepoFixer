"""Deterministic AST-result to language-specific semantic-code chunks."""
from __future__ import annotations

from app.parsing.models import CodeSymbol, PythonModuleResult
from app.rag.models import CodeChunk


class PythonChunker:
    """Create non-overlapping class, method, and function chunks from Python AST output."""

    def __init__(self, max_chars: int = 8_000) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self._max_chars = max_chars

    def chunk(self, module: PythonModuleResult, repository_id: str, commit_sha: str) -> tuple[CodeChunk, ...]:
        if module.error:
            return ()
        imports = tuple(self._format_import(item.module, item.names) for item in module.imports)
        symbols = tuple(symbol for symbol in module.symbols if symbol.kind not in {"nested_function", "nested_class"})
        chunks: list[CodeChunk] = []
        for symbol in symbols:
            source = self._class_source_without_methods(symbol, symbols) if symbol.kind == "class" else symbol.source
            chunks.extend(self._chunks_for_symbol(symbol, source, module, repository_id, commit_sha, imports))
        return tuple(chunks)

    @staticmethod
    def _format_import(module: str | None, names: tuple[object, ...]) -> str:
        formatted = ", ".join(name.name if name.alias is None else f"{name.name} as {name.alias}" for name in names)  # type: ignore[attr-defined]
        return f"from {module} import {formatted}" if module else f"import {formatted}"

    @staticmethod
    def _class_source_without_methods(symbol: CodeSymbol, symbols: tuple[CodeSymbol, ...]) -> str:
        lines = symbol.source.splitlines(keepends=True)
        for child in symbols:
            if child.kind != "method" or child.parent_class != symbol.qualified_name:
                continue
            start = max(0, child.line_start - symbol.line_start)
            end = min(len(lines), child.line_end - symbol.line_start + 1)
            lines[start:end] = ["\n"] * (end - start)
        return "".join(lines).rstrip()

    def _chunks_for_symbol(self, symbol: CodeSymbol, source: str, module: PythonModuleResult, repository_id: str, commit_sha: str, imports: tuple[str, ...]) -> tuple[CodeChunk, ...]:
        parts = self._split_source(source)
        result: list[CodeChunk] = []
        offset = 0
        for index, part in enumerate(parts):
            line_count = max(1, len(part.splitlines()))
            line_start = symbol.line_start + offset
            line_end = min(symbol.line_end, line_start + line_count - 1)
            name = symbol.qualified_name if index == 0 else f"{symbol.qualified_name}#part{index + 1}"
            result.append(CodeChunk.build(repository_id=repository_id, commit_sha=commit_sha, path=module.relative_path, language="python", symbol_name=name, symbol_type=symbol.kind, parent_symbol=symbol.parent_class, module_name=module.module_name, line_start=line_start, line_end=line_end, content=part, imports=imports, docstring=symbol.docstring))
            offset += line_count
        return tuple(result)

    def _split_source(self, source: str) -> tuple[str, ...]:
        if len(source) <= self._max_chars:
            return (source,)
        parts: list[str] = []
        current = ""
        for line in source.splitlines(keepends=True):
            if current and len(current) + len(line) > self._max_chars:
                parts.append(current)
                current = ""
            current += line
        if current:
            parts.append(current)
        return tuple(parts)
