from __future__ import annotations

from pathlib import Path

from app.parsing.python_ast import PythonAstParser


def test_extracts_functions_classes_methods_nested_symbols_and_imports() -> None:
    source = '''"""Module docs."""
import os
from package import item

def top(value: int) -> int:
    """Top docs."""
    def inner() -> int:
        return value
    return inner()

class Parent:
    """Class docs."""
    def method(self):
        return 1
    class Nested:
        def child(self):
            return 2
'''
    result = PythonAstParser().parse_source(source, "pkg/sample.py")

    assert result.error is None
    assert result.module_name == "pkg.sample"
    assert result.docstring == "Module docs."
    assert [(item.module, [(name.name, name.alias) for name in item.names]) for item in result.imports] == [
        (None, [("os", None)]),
        ("package", [("item", None)]),
    ]
    by_name = {item.qualified_name: item for item in result.symbols}
    assert by_name["top"].kind == "function"
    assert by_name["top"].docstring == "Top docs."
    assert by_name["top.inner"].kind == "nested_function"
    assert by_name["Parent"].kind == "class"
    assert by_name["Parent"].docstring == "Class docs."
    assert by_name["Parent.method"].kind == "method"
    assert by_name["Parent.Nested"].kind == "nested_class"
    assert by_name["Parent.Nested.child"].kind == "method"
    assert by_name["top"].line_start == 5
    assert by_name["top"].line_end == 9
    assert "def top" in by_name["top"].source
    assert by_name["top"].is_async is False


def test_handles_empty_and_invalid_files_without_raising(tmp_path: Path) -> None:
    parser = PythonAstParser()
    empty = parser.parse_source("", "empty.py")
    invalid = parser.parse_source("def broken(:\n", "broken.py")
    valid_path = tmp_path / "valid.py"
    invalid_path = tmp_path / "invalid.py"
    valid_path.write_text("def okay():\n    return 1\n", encoding="utf-8")
    invalid_path.write_text("def nope(:\n", encoding="utf-8")
    multiple = parser.parse_files([(valid_path, Path("valid.py")), (invalid_path, Path("invalid.py"))])

    assert empty.error is None and empty.symbols == ()
    assert invalid.error == "syntax error at line 1"
    assert multiple[0].symbols[0].name == "okay"
    assert multiple[1].error == "syntax error at line 1"


def test_extracts_decorators_aliases_async_and_control_flow_definitions() -> None:
    source = '''import package as pkg
from .helpers import item as local_item

if enabled:
    @first
    @second(value)
    async def decorated():
        return 1
'''
    result = PythonAstParser().parse_source(source, "feature.py")

    symbol = result.symbols[0]
    assert symbol.name == "decorated"
    assert symbol.is_async is True
    assert symbol.line_start == 5
    assert symbol.source.lstrip().startswith("@first\n    @second(value)\n    async def decorated")
    assert [(item.module, [(name.name, name.alias) for name in item.names]) for item in result.imports] == [
        (None, [("package", "pkg")]),
        (".helpers", [("item", "local_item")]),
    ]


def test_honors_encoding_and_keeps_absolute_parse_path_module_name_stable(tmp_path: Path) -> None:
    encoded = tmp_path / "encoded.py"
    encoded.write_bytes(b"# coding: latin-1\nvalue = '\xe9'\n")
    missing = tmp_path / "missing.py"
    parser = PythonAstParser()

    parsed = parser.parse_path(encoded)
    multiple = parser.parse_files([(encoded, Path("encoded.py")), (missing, Path("missing.py"))])

    assert parsed.module_name == "encoded"
    assert parsed.error is None
    assert multiple[0].error is None
    assert multiple[1].error == "unable to read source: FileNotFoundError"
