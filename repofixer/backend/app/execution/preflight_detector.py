"""Static repository environment, runtime, nested-manifest, and setup.py AST detection."""

from __future__ import annotations

import ast
import configparser
from hashlib import sha256
from pathlib import Path
import re
import tomllib

from pydantic import BaseModel, ConfigDict, Field

from app.execution.ast_dependencies import discover_ast_imports
from app.execution.command_selector import ALLOWED_TEST_COMMANDS, PythonTestCommandSelector
from app.execution.dependencies import PythonDependencyManifestParser

_MANIFEST_FILENAMES = frozenset(
    {
        "requirements.txt",
        "requirements-dev.txt",
        "requirements-test.txt",
        "pyproject.toml",
        "setup.cfg",
        "setup.py",
        "uv.lock",
        "poetry.lock",
        "Pipfile.lock",
    }
)
_RUNTIME_VERSION_RE = re.compile(r"(\d+\.\d+(?:\.\d+)?)")
_SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", ".tox", ".mypy_cache", ".pytest_cache"})


class StaticRuntimeHint(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_file: str
    raw_specifier: str
    major_minor: str | None = None


class StaticPreflightScan(BaseModel):
    model_config = ConfigDict(frozen=True)

    runtime_hints: tuple[StaticRuntimeHint, ...] = ()
    detected_python_version: str | None = None
    candidate_python_versions: tuple[str, ...] = ()
    ambiguous_runtime: bool = False
    manifests_found: tuple[str, ...] = ()
    project_roots: tuple[str, ...] = (".",)
    selected_project_root: str = "."
    ambiguous_project_root: bool = False
    setup_py_requires: tuple[str, ...] = ()
    inferred_packages: tuple[str, ...] = ()
    candidate_test_commands: tuple[str, ...] = ()
    selected_test_command_id: str | None = None
    ambiguous_test_command: bool = False
    dependency_fingerprint: str


def _extract_major_minor(spec: str) -> str | None:
    match = _RUNTIME_VERSION_RE.search(spec)
    if not match:
        return None
    parts = match.group(1).split(".")
    return f"{parts[0]}.{parts[1]}" if len(parts) >= 2 else None


def _parse_setup_py_statically(path: Path) -> tuple[str | None, tuple[str, ...]]:
    """Extract python_requires and install_requires from setup.py via ast.parse without executing."""
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(path))
    except (OSError, SyntaxError):
        return None, ()

    python_req: str | None = None
    install_reqs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name != "setup":
                continue
            for kw in node.keywords:
                if kw.arg == "python_requires" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    python_req = kw.value.value.strip()
                elif kw.arg == "install_requires" and isinstance(kw.value, (ast.List, ast.Tuple)):
                    for elt in kw.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value.strip():
                            install_reqs.append(elt.value.strip())
    return python_req, tuple(install_reqs)


def scan_repository_environment(
    workspace_path: Path,
    *,
    preferred_project_root: str | None = None,
    preferred_python_version: str | None = None,
    preferred_test_command_id: str | None = None,
) -> StaticPreflightScan:
    """Statically inspect runtime hints, manifests (including nested), setup.py, and test commands."""
    manifests: list[str] = []
    roots_set: set[str] = set()
    runtime_hints: list[StaticRuntimeHint] = []
    setup_py_reqs: list[str] = []

    def _walk(current: Path, depth: int) -> None:
        if depth > 3:
            return
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if entry.name not in _SKIP_DIRS:
                    _walk(entry, depth + 1)
                continue
            rel = entry.relative_to(workspace_path).as_posix()
            rel_parent = entry.parent.relative_to(workspace_path).as_posix() or "."
            if entry.name in _MANIFEST_FILENAMES:
                manifests.append(rel)
                roots_set.add(rel_parent)
            if entry.name == ".python-version":
                raw = entry.read_text(encoding="utf-8", errors="replace").strip()
                if raw:
                    runtime_hints.append(StaticRuntimeHint(source_file=rel, raw_specifier=raw, major_minor=_extract_major_minor(raw)))
            elif entry.name == "runtime.txt":
                raw = entry.read_text(encoding="utf-8", errors="replace").strip()
                if raw:
                    runtime_hints.append(StaticRuntimeHint(source_file=rel, raw_specifier=raw, major_minor=_extract_major_minor(raw)))
            elif entry.name == "pyproject.toml":
                try:
                    data = tomllib.loads(entry.read_text(encoding="utf-8", errors="replace"))
                    req_py = data.get("project", {}).get("requires-python")
                    if isinstance(req_py, str) and req_py.strip():
                        runtime_hints.append(
                            StaticRuntimeHint(source_file=rel, raw_specifier=req_py.strip(), major_minor=_extract_major_minor(req_py))
                        )
                except Exception:
                    pass
            elif entry.name == "setup.cfg":
                cp = configparser.ConfigParser()
                try:
                    cp.read_string(entry.read_text(encoding="utf-8", errors="replace"))
                    req_py = cp.get("options", "python_requires", fallback="").strip()
                    if req_py:
                        runtime_hints.append(
                            StaticRuntimeHint(source_file=rel, raw_specifier=req_py, major_minor=_extract_major_minor(req_py))
                        )
                except Exception:
                    pass
            elif entry.name == "setup.py":
                py_req, reqs = _parse_setup_py_statically(entry)
                if py_req:
                    runtime_hints.append(
                        StaticRuntimeHint(source_file=rel, raw_specifier=py_req, major_minor=_extract_major_minor(py_req))
                    )
                setup_py_reqs.extend(reqs)

    _walk(workspace_path, 0)

    project_roots = tuple(sorted(roots_set)) if roots_set else (".",)
    selected_root = (
        preferred_project_root
        if preferred_project_root and preferred_project_root in project_roots
        else ("." if "." in project_roots else project_roots[0])
    )
    ambiguous_root = len(project_roots) > 1 and preferred_project_root is None

    candidate_versions = tuple(
        dict.fromkeys(h.major_minor for h in runtime_hints if h.major_minor is not None)
    )
    ambiguous_runtime = len(candidate_versions) > 1 and preferred_python_version is None
    if preferred_python_version:
        detected_py = preferred_python_version
    elif len(candidate_versions) == 1:
        detected_py = candidate_versions[0]
    else:
        detected_py = candidate_versions[0] if candidate_versions else None

    target_root_path = workspace_path if selected_root == "." else (workspace_path / selected_root)
    manifest_parser = PythonDependencyManifestParser()
    parsed_deps = manifest_parser.parse(target_root_path)
    ast_discovery = discover_ast_imports(target_root_path)
    inferred_pkgs = tuple(
        sorted(
            {
                *parsed_deps.resolved_requirements,
                *setup_py_reqs,
                *(imp.distribution_name for imp in ast_discovery.imports if imp.distribution_name),
            }
        )
    )

    selector = PythonTestCommandSelector()
    fw = selector.detect_framework(target_root_path)
    candidate_cmds: list[str] = []
    if fw.supported and fw.command_id:
        candidate_cmds.append(fw.command_id)
    if (target_root_path / "tests").is_dir() or any(target_root_path.glob("test_*.py")):
        for cmd_id in ("pytest", "python_unittest_discover"):
            if cmd_id not in candidate_cmds and cmd_id in ALLOWED_TEST_COMMANDS:
                candidate_cmds.append(cmd_id)

    ambiguous_cmd = len(candidate_cmds) > 1 and preferred_test_command_id is None and not fw.supported
    selected_cmd = (
        preferred_test_command_id
        if preferred_test_command_id and preferred_test_command_id in ALLOWED_TEST_COMMANDS
        else (fw.command_id if fw.supported else (candidate_cmds[0] if candidate_cmds else None))
    )

    fp_hasher = sha256()
    fp_hasher.update((selected_root + "\n").encode("utf-8"))
    fp_hasher.update(((detected_py or "3.12") + "\n").encode("utf-8"))
    for rel in sorted(manifests):
        fp_hasher.update(rel.encode("utf-8"))
        try:
            fp_hasher.update((workspace_path / rel).read_bytes())
        except OSError:
            pass
    for pkg in inferred_pkgs:
        fp_hasher.update(pkg.encode("utf-8"))

    return StaticPreflightScan(
        runtime_hints=tuple(runtime_hints),
        detected_python_version=detected_py,
        candidate_python_versions=candidate_versions,
        ambiguous_runtime=ambiguous_runtime,
        manifests_found=tuple(sorted(manifests)),
        project_roots=project_roots,
        selected_project_root=selected_root,
        ambiguous_project_root=ambiguous_root,
        setup_py_requires=tuple(dict.fromkeys(setup_py_reqs)),
        inferred_packages=inferred_pkgs,
        candidate_test_commands=tuple(candidate_cmds),
        selected_test_command_id=selected_cmd,
        ambiguous_test_command=ambiguous_cmd,
        dependency_fingerprint=fp_hasher.hexdigest(),
    )
