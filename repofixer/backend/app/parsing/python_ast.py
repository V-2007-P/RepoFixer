"""Python AST extraction that isolates failures to individual files."""

from __future__ import annotations

import ast
from pathlib import Path
import tokenize
from typing import Literal, Sequence

from app.parsing.models import CodeSymbol, ImportedName, ImportStatement, PythonModuleResult


class PythonAstParser:
    """Extract module metadata, imports, and classes/functions from Python code."""

    def parse_path(self, path: Path, relative_path: Path | None = None) -> PythonModuleResult:
        relative = relative_path or Path(path.name)
        module_name = self._module_name(relative)
        try:
            with tokenize.open(path) as source_file:
                source = source_file.read()
        except (OSError, UnicodeDecodeError, SyntaxError) as error:
            return self._failure(relative, module_name, f"unable to read source: {error.__class__.__name__}")
        return self.parse_source(source, relative)

    def parse_source(self, source: str, relative_path: Path | str = Path("module.py")) -> PythonModuleResult:
        relative = Path(relative_path)
        module_name = self._module_name(relative)
        try:
            tree = ast.parse(source, filename=relative.as_posix(), type_comments=True)
        except (SyntaxError, ValueError) as error:
            detail = f"syntax error at line {error.lineno}" if isinstance(error, SyntaxError) and error.lineno else "unsupported syntax"
            return self._failure(relative, module_name, detail)

        imports = tuple(self._imports(tree))
        symbols: list[CodeSymbol] = []
        self._symbols(tree.body, source, module_name, (), None, False, symbols)
        return PythonModuleResult(
            relative_path=relative.as_posix(),
            module_name=module_name,
            docstring=ast.get_docstring(tree, clean=False),
            imports=imports,
            symbols=tuple(symbols),
        )

    def parse_files(self, paths: list[tuple[Path, Path]]) -> tuple[PythonModuleResult, ...]:
        """Parse paths independently; a failure result never stops later paths."""
        return tuple(self.parse_path(path, relative) for path, relative in paths)

    @staticmethod
    def _module_name(relative_path: Path) -> str:
        parts = list(relative_path.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts.pop()
        return ".".join(parts) or "__init__"

    @staticmethod
    def _failure(relative: Path, module_name: str, error: str) -> PythonModuleResult:
        return PythonModuleResult(
            relative_path=relative.as_posix(), module_name=module_name, docstring=None, imports=(), symbols=(), error=error
        )

    @staticmethod
    def _imports(tree: ast.Module) -> list[ImportStatement]:
        imports: list[ImportStatement] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.append(
                    ImportStatement(
                        module=None,
                        names=tuple(ImportedName(name=alias.name, alias=alias.asname) for alias in node.names),
                        line_start=node.lineno,
                        line_end=node.end_lineno or node.lineno,
                    )
                )
            elif isinstance(node, ast.ImportFrom):
                module = "." * node.level + (node.module or "")
                imports.append(
                    ImportStatement(
                        module=module,
                        names=tuple(ImportedName(name=alias.name, alias=alias.asname) for alias in node.names),
                        line_start=node.lineno,
                        line_end=node.end_lineno or node.lineno,
                    )
                )
        return sorted(imports, key=lambda item: (item.line_start, item.module or ""))

    def _symbols(
        self,
        body: Sequence[ast.AST],
        source: str,
        module_name: str,
        parents: tuple[str, ...],
        parent_class: str | None,
        direct_parent_is_class: bool,
        output: list[CodeSymbol],
    ) -> None:
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for child in ast.iter_child_nodes(node):
                    self._symbols([child], source, module_name, parents, parent_class, direct_parent_is_class, output)
                continue
            is_class = isinstance(node, ast.ClassDef)
            is_async = isinstance(node, ast.AsyncFunctionDef)
            kind: Literal["function", "class", "method", "nested_function", "nested_class"]
            next_parent_class: str | None
            if is_class:
                kind = "class" if not parents else "nested_class"
                next_parent_class = node.name if parent_class is None else f"{parent_class}.{node.name}"
            elif direct_parent_is_class:
                kind = "method"
                next_parent_class = parent_class
            else:
                kind = "function" if not parents else "nested_function"
                next_parent_class = parent_class
            qualified_name = ".".join((*parents, node.name))
            output.append(
                CodeSymbol(
                    kind=kind,
                    name=node.name,
                    qualified_name=qualified_name,
                    line_start=self._start_line(node),
                    line_end=node.end_lineno or node.lineno,
                    source=self._source_with_decorators(source, node),
                    docstring=ast.get_docstring(node, clean=False),
                    is_async=is_async,
                    parent_module=module_name,
                    parent_class=parent_class,
                )
            )
            self._symbols(
                node.body,
                source,
                module_name,
                (*parents, node.name),
                next_parent_class,
                is_class,
                output,
            )

    @staticmethod
    def _start_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
        return min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])

    @staticmethod
    def _source_with_decorators(source: str, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> str:
        start_line = PythonAstParser._start_line(node)
        end_line = node.end_lineno or node.lineno
        return "".join(source.splitlines(keepends=True)[start_line - 1 : end_line])
