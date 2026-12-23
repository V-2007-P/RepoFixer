"""Static, non-executing Python AST import discovery and conservative distribution mapping."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

ImportLocation = Literal["production", "test"]
ImportClassification = Literal[
    "stdlib",
    "local",
    "relative",
    "third_party_mapped",
    "third_party_optional",
    "type_checking",
    "unknown",
]
MappingConfidence = Literal["exact", "optional", "type_checking", "excluded", "unresolved"]

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        "node_modules",
        "dist",
        "build",
        ".tox",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)
_MAX_PY_BYTES = 512_000
_MAX_PY_FILES = 2_000

# Conservative, explicit import-module -> PyPI distribution mapping.
# Unknown modules are never guessed and are surfaced as unresolved for human review.
CONSERVATIVE_IMPORT_TO_DIST: dict[str, str] = {
    "aiohttp": "aiohttp",
    "attrs": "attrs",
    "boto3": "boto3",
    "botocore": "botocore",
    "bs4": "beautifulsoup4",
    "celery": "celery",
    "certifi": "certifi",
    "chardet": "chardet",
    "click": "click",
    "Crypto": "pycryptodome",
    "cv2": "opencv-python",
    "dateutil": "python-dateutil",
    "dotenv": "python-dotenv",
    "fastapi": "fastapi",
    "flask": "Flask",
    "grpc": "grpcio",
    "httpx": "httpx",
    "jinja2": "Jinja2",
    "jose": "python-jose",
    "jwt": "PyJWT",
    "lxml": "lxml",
    "matplotlib": "matplotlib",
    "numpy": "numpy",
    "packaging": "packaging",
    "pandas": "pandas",
    "PIL": "Pillow",
    "pkg_resources": "setuptools",
    "psutil": "psutil",
    "psycopg2": "psycopg2-binary",
    "pydantic": "pydantic",
    "pymongo": "pymongo",
    "pytest": "pytest",
    "redis": "redis",
    "requests": "requests",
    "scipy": "scipy",
    "seaborn": "seaborn",
    "setuptools": "setuptools",
    "sklearn": "scikit-learn",
    "sqlalchemy": "SQLAlchemy",
    "starlette": "starlette",
    "toml": "toml",
    "tomli": "tomli",
    "torch": "torch",
    "tornado": "tornado",
    "transformers": "transformers",
    "typing_extensions": "typing-extensions",
    "urllib3": "urllib3",
    "uvicorn": "uvicorn",
    "werkzeug": "Werkzeug",
    "yaml": "PyYAML",
}


class DiscoveredImport(BaseModel):
    """Structured record of a statically discovered Python import."""

    model_config = ConfigDict(frozen=True)

    module_name: str
    source_file: str
    line: int
    location: ImportLocation
    classification: ImportClassification
    distribution_name: str | None = None
    confidence: MappingConfidence
    provenance: str
    alias: str | None = None


class AstDependencyDiscoveryResult(BaseModel):
    """Result of non-executing Python AST import inspection across a workspace."""

    model_config = ConfigDict(frozen=True)

    imports: tuple[DiscoveredImport, ...] = ()
    local_modules: tuple[str, ...] = ()
    unresolved_imports: tuple[DiscoveredImport, ...] = ()
    optional_imports: tuple[DiscoveredImport, ...] = ()
    type_checking_imports: tuple[DiscoveredImport, ...] = ()


def _is_test_path(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    filename = parts[-1] if parts else ""
    if any(part in {"tests", "test"} for part in parts[:-1]):
        return True
    return filename.startswith("test_") or filename.endswith("_test.py")


def _collect_local_modules(root: Path, py_files: list[Path]) -> set[str]:
    local: set[str] = set()
    for path in py_files:
        rel = path.relative_to(root)
        parts = rel.parts
        if len(parts) == 1:
            if parts[0] != "__init__.py":
                local.add(path.stem)
        elif parts[0] == "src" and len(parts) >= 2:
            candidate = parts[1]
            if candidate.endswith(".py"):
                if candidate != "__init__.py":
                    local.add(Path(candidate).stem)
            else:
                local.add(candidate)
        else:
            if (root / parts[0] / "__init__.py").is_file() or parts[0] in {"tests", "test"}:
                local.add(parts[0])
            if parts[0] in {"tests", "test"} and path.stem != "__init__":
                local.add(path.stem)
    return local


def _iter_safe_python_files(root: Path) -> list[Path]:
    found: list[Path] = []
    if not root.exists() or not root.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _SKIP_DIRS and not (Path(dirpath) / d).is_symlink()
        )
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            fpath = Path(dirpath) / fname
            if fpath.is_symlink():
                continue
            try:
                resolved = fpath.resolve()
                resolved.relative_to(root)
                if resolved.stat().st_size > _MAX_PY_BYTES:
                    continue
            except (OSError, ValueError):
                continue
            found.append(resolved)
            if len(found) >= _MAX_PY_FILES:
                return found
    return found


def _is_type_checking_test(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _catches_import_error(handlers: list[ast.ExceptHandler]) -> bool:
    for handler in handlers:
        if handler.type is None:
            return True
        if isinstance(handler.type, ast.Name) and handler.type.id in {
            "ImportError",
            "ModuleNotFoundError",
        }:
            return True
        if isinstance(handler.type, ast.Tuple):
            for elt in handler.type.elts:
                if isinstance(elt, ast.Name) and elt.id in {
                    "ImportError",
                    "ModuleNotFoundError",
                }:
                    return True
    return False


class _ImportVisitor(ast.NodeVisitor):
    def __init__(
        self,
        *,
        rel_path: str,
        location: ImportLocation,
        local_modules: set[str],
        stdlib_modules: frozenset[str],
    ) -> None:
        self._rel_path = rel_path
        self._location = location
        self._local_modules = local_modules
        self._stdlib_modules = stdlib_modules
        self._in_type_checking = False
        self._in_optional_try = False
        self.records: list[DiscoveredImport] = []

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking_test(node.test):
            prev = self._in_type_checking
            self._in_type_checking = True
            for stmt in node.body:
                self.visit(stmt)
            self._in_type_checking = prev
            for stmt in node.orelse:
                self.visit(stmt)
            return
        self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> None:
        is_opt = _catches_import_error(node.handlers)
        prev = self._in_optional_try
        if is_opt:
            self._in_optional_try = True
        for stmt in node.body:
            self.visit(stmt)
        self._in_optional_try = prev
        for handler in node.handlers:
            for stmt in handler.body:
                self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)
        for stmt in node.finalbody:
            self.visit(stmt)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            top = alias.name.split(".", 1)[0]
            self._record(
                top_module=top,
                line=node.lineno,
                is_relative=False,
                alias_name=alias.asname,
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level > 0:
            self._record(
                top_module=node.module or ".",
                line=node.lineno,
                is_relative=True,
                alias_name=None,
            )
            return
        if not node.module:
            return
        top = node.module.split(".", 1)[0]
        self._record(
            top_module=top,
            line=node.lineno,
            is_relative=False,
            alias_name=None,
        )

    def _record(
        self,
        *,
        top_module: str,
        line: int,
        is_relative: bool,
        alias_name: str | None,
    ) -> None:
        if is_relative:
            classification: ImportClassification = "relative"
            dist_name: str | None = None
            confidence: MappingConfidence = "excluded"
            provenance = f"relative import at {self._rel_path}:{line}"
        elif top_module in self._stdlib_modules:
            classification = "stdlib"
            dist_name = None
            confidence = "excluded"
            provenance = f"stdlib ({sys.version_info.major}.{sys.version_info.minor}) at {self._rel_path}:{line}"
        elif top_module in self._local_modules:
            classification = "local"
            dist_name = None
            confidence = "excluded"
            provenance = f"local repository module at {self._rel_path}:{line}"
        elif self._in_type_checking:
            classification = "type_checking"
            dist_name = CONSERVATIVE_IMPORT_TO_DIST.get(top_module)
            confidence = "type_checking"
            provenance = f"TYPE_CHECKING guard at {self._rel_path}:{line}"
        elif self._in_optional_try:
            classification = "third_party_optional"
            dist_name = CONSERVATIVE_IMPORT_TO_DIST.get(top_module)
            confidence = "optional" if dist_name is not None else "unresolved"
            provenance = f"optional ImportError handler at {self._rel_path}:{line}"
        elif top_module in CONSERVATIVE_IMPORT_TO_DIST:
            classification = "third_party_mapped"
            dist_name = CONSERVATIVE_IMPORT_TO_DIST[top_module]
            confidence = "exact"
            provenance = f"conservative mapping ({top_module} -> {dist_name}) at {self._rel_path}:{line}"
        else:
            classification = "unknown"
            dist_name = None
            confidence = "unresolved"
            provenance = f"unmapped import '{top_module}' at {self._rel_path}:{line}"

        self.records.append(
            DiscoveredImport(
                module_name=top_module,
                source_file=self._rel_path,
                line=line,
                location=self._location,
                classification=classification,
                distribution_name=dist_name,
                confidence=confidence,
                provenance=provenance,
                alias=alias_name,
            )
        )


def discover_ast_imports(workspace_path: Path) -> AstDependencyDiscoveryResult:
    """Inspect Python source and test files via AST without executing repository code."""
    root = workspace_path.resolve()
    py_files = _iter_safe_python_files(root)
    local_modules = _collect_local_modules(root, py_files)
    stdlib_modules = frozenset(sys.stdlib_module_names) | frozenset(sys.builtin_module_names)

    all_records: list[DiscoveredImport] = []
    for fpath in py_files:
        rel_posix = fpath.relative_to(root).as_posix()
        location: ImportLocation = "test" if _is_test_path(rel_posix) else "production"
        try:
            source = fpath.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source, filename=rel_posix)
        except (OSError, SyntaxError, ValueError):
            continue
        visitor = _ImportVisitor(
            rel_path=rel_posix,
            location=location,
            local_modules=local_modules,
            stdlib_modules=stdlib_modules,
        )
        visitor.visit(tree)
        all_records.extend(visitor.records)

    unresolved = tuple(r for r in all_records if r.classification == "unknown")
    optional = tuple(r for r in all_records if r.classification == "third_party_optional")
    type_checking = tuple(r for r in all_records if r.classification == "type_checking")
    return AstDependencyDiscoveryResult(
        imports=tuple(all_records),
        local_modules=tuple(sorted(local_modules)),
        unresolved_imports=unresolved,
        optional_imports=optional,
        type_checking_imports=type_checking,
    )
