"""Static Python dependency manifest parser, lockfile graph resolver, and conflict engine."""

from __future__ import annotations

import ast
import configparser
import hashlib
import json
import os
import posixpath
import re
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.execution.ast_dependencies import (
    AstDependencyDiscoveryResult,
    DiscoveredImport,
    discover_ast_imports,
)

DependencyGroup = Literal["runtime", "test", "dev"]
DiagnosticSeverity = Literal["warning", "blocking"]

_MAX_MANIFEST_BYTES = 512_000
_MAX_INCLUDE_DEPTH = 10
_DEP_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9_.-]*)")
_PEP503_NORMALIZE_RE = re.compile(r"[-_.]+")
_REQ_SPLIT_MARKER_RE = re.compile(r"\s*;\s*")
_SPECIFIER_TOKEN_RE = re.compile(r"(===|==|~=|!=|<=|>=|<|>)\s*([A-Za-z0-9.*+_!-]+)")
_VCS_PREFIXES = ("git+", "hg+", "svn+", "bzr+")
_URL_PREFIXES = ("http://", "https://", "file://")
_ALLOWED_PYPI_HOSTS = frozenset({"pypi.org", "files.pythonhosted.org"})
_TEST_EXTRA_NAMES = frozenset({"test", "tests", "testing"})


def normalize_package_name(name: str) -> str:
    """Normalize a Python package name per PEP 503."""
    return _PEP503_NORMALIZE_RE.sub("-", name.strip()).lower()


def canonicalize_requirements(requirements: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Normalize, deduplicate, and deterministically sort requirement lines."""
    canonical: list[str] = []
    seen: set[str] = set()
    for raw in requirements:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        req_part, marker_part = (stripped.split(";", 1) + [""])[:2]
        req_part = req_part.strip()
        marker_part = marker_part.strip()
        match = _DEP_NAME_RE.match(req_part)
        if match:
            raw_name = match.group(1)
            rest = req_part[match.end():].strip()
            extras = ""
            if rest.startswith("[") and "]" in rest:
                bracket_end = rest.index("]") + 1
                extras_inner = ",".join(
                    sorted(normalize_package_name(e) for e in rest[1:bracket_end - 1].split(",") if e.strip())
                )
                extras = f"[{extras_inner}]" if extras_inner else ""
                rest = rest[bracket_end:].strip()
            spec_tokens = ",".join(
                f"{op}{ver}" for op, ver in _SPECIFIER_TOKEN_RE.findall(rest)
            )
            norm_req = f"{normalize_package_name(raw_name)}{extras}{spec_tokens or rest}"
        else:
            norm_req = req_part
        full = f"{norm_req} ; {marker_part}" if marker_part else norm_req
        if full not in seen:
            seen.add(full)
            canonical.append(full)
    return tuple(sorted(canonical))


class TargetPlatformProfile(BaseModel):
    """Target M4 container Python/OS profile used for static marker evaluation."""

    model_config = ConfigDict(frozen=True)

    python_version: str = "3.12"
    python_full_version: str = "3.12.16"
    sys_platform: str = "linux"
    os_name: str = "posix"
    platform_system: str = "Linux"
    platform_machine: str = "x86_64"
    implementation_name: str = "cpython"


class DependencySpec(BaseModel):
    """Normalized dependency declaration extracted statically from a manifest or lockfile."""

    model_config = ConfigDict(frozen=True)

    name: str
    normalized_name: str
    specifier: str = ""
    extras: tuple[str, ...] = ()
    marker: str | None = None
    group: DependencyGroup = "runtime"
    source_manifest: str
    hashes: tuple[str, ...] = ()
    provenance: Literal["manifest", "lockfile", "ast_inference"] = "manifest"
    import_evidence: tuple[str, ...] = ()


class ManifestDiagnostic(BaseModel):
    """Structured conflict, unsupported feature, or warning diagnostic."""

    model_config = ConfigDict(frozen=True)

    code: str
    severity: DiagnosticSeverity
    message: str
    manifest_path: str | None = None


class ParsedDependencyManifest(BaseModel):
    """Complete static dependency resolution result for a Python workspace."""

    model_config = ConfigDict(frozen=True)

    manifests_found: tuple[str, ...] = ()
    lockfiles_found: tuple[str, ...] = ()
    lockfile_hashes: dict[str, str] = Field(default_factory=dict)
    requires_python: str | None = None
    runtime_deps: tuple[DependencySpec, ...] = ()
    test_deps: tuple[DependencySpec, ...] = ()
    dev_deps: tuple[DependencySpec, ...] = ()
    resolved_requirements: tuple[str, ...] = ()
    conflicts: tuple[ManifestDiagnostic, ...] = ()
    unsupported_diagnostics: tuple[ManifestDiagnostic, ...] = ()
    warnings: tuple[ManifestDiagnostic, ...] = ()
    is_provisionable: bool = True
    has_external_dependencies: bool = False
    ast_discovery: AstDependencyDiscoveryResult | None = None
    undeclared_imports: tuple[DiscoveredImport, ...] = ()
    unresolved_imports: tuple[DiscoveredImport, ...] = ()
    inferred_dependencies_used: bool = False


class _MarkerEvalError(ValueError):
    """Raised when a PEP 508 environment marker cannot be statically evaluated."""


def evaluate_pep508_marker(marker: str, platform: TargetPlatformProfile) -> bool:
    """Safely evaluate a PEP 508 environment marker without using eval()."""
    env_vars: dict[str, str] = {
        "python_version": platform.python_version,
        "python_full_version": platform.python_full_version,
        "sys_platform": platform.sys_platform,
        "os_name": platform.os_name,
        "platform_system": platform.platform_system,
        "platform_machine": platform.platform_machine,
        "implementation_name": platform.implementation_name,
    }
    try:
        tree = ast.parse(marker.strip(), mode="eval")
    except SyntaxError as error:
        raise _MarkerEvalError(f"malformed marker syntax: {marker}") from error

    def _eval_node(node: ast.AST) -> object:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(bool(_eval_node(v)) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(bool(_eval_node(v)) for v in node.values)
            raise _MarkerEvalError(f"unsupported boolean operator in marker: {marker}")
        if isinstance(node, ast.Name):
            if node.id not in env_vars:
                raise _MarkerEvalError(f"unsupported marker variable '{node.id}'")
            return env_vars[node.id]
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            left = str(_eval_node(node.left))
            right = str(_eval_node(node.comparators[0]))
            op = node.ops[0]
            if isinstance(op, ast.Eq):
                return left == right
            if isinstance(op, ast.NotEq):
                return left != right
            if isinstance(op, ast.In):
                return left in right
            if isinstance(op, ast.NotIn):
                return left not in right
            if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                return _compare_versions(left, right, op)
            raise _MarkerEvalError(f"unsupported comparison operator in marker: {marker}")
        raise _MarkerEvalError(f"unsupported expression in marker: {marker}")

    result = _eval_node(tree)
    if not isinstance(result, bool):
        raise _MarkerEvalError(f"marker did not evaluate to boolean: {marker}")
    return result


def _parse_ver_tuple(raw: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in raw.strip().split("."):
        digits = re.match(r"^(\d+)", piece)
        if not digits:
            break
        parts.append(int(digits.group(1)))
    if not parts:
        raise _MarkerEvalError(f"invalid version token '{raw}'")
    return tuple(parts)


def _compare_versions(left: str, right: str, op: ast.cmpop) -> bool:
    lv = _parse_ver_tuple(left)
    rv = _parse_ver_tuple(right)
    max_len = max(len(lv), len(rv))
    lv_pad = lv + (0,) * (max_len - len(lv))
    rv_pad = rv + (0,) * (max_len - len(rv))
    if isinstance(op, ast.Lt):
        return lv_pad < rv_pad
    if isinstance(op, ast.LtE):
        return lv_pad <= rv_pad
    if isinstance(op, ast.Gt):
        return lv_pad > rv_pad
    if isinstance(op, ast.GtE):
        return lv_pad >= rv_pad
    raise _MarkerEvalError("unsupported version comparison")


def _check_python_requires(spec: str, target_version: str) -> bool:
    """Return True if target_version satisfies all comma-separated clauses of requires-python."""
    tv = _parse_ver_tuple(target_version)
    for clause in spec.split(","):
        stripped = clause.strip()
        if not stripped:
            continue
        match = _SPECIFIER_TOKEN_RE.fullmatch(stripped)
        if not match:
            return True
        op, ver_raw = match.group(1), match.group(2)
        rv = _parse_ver_tuple(ver_raw.rstrip(".*"))
        max_len = max(len(tv), len(rv))
        tv_p = tv + (0,) * (max_len - len(tv))
        rv_p = rv + (0,) * (max_len - len(rv))
        if op == ">=" and not (tv_p >= rv_p):
            return False
        if op == ">" and not (tv_p > rv_p):
            return False
        if op == "<=" and not (tv_p <= rv_p):
            return False
        if op == "<" and not (tv_p < rv_p):
            return False
        if op == "==" and not ver_raw.endswith(".*") and not (tv_p == rv_p):
            return False
        if op == "!=" and tv_p == rv_p:
            return False
    return True


class _UnsupportedSpecifierError(ValueError):
    """Raised when a PEP 440 specifier cannot be parsed or compared safely."""


def _pad_ver(ver: tuple[int, ...], length: int) -> tuple[int, ...]:
    return ver + (0,) * (length - len(ver))


def _cmp_ver(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    m = max(len(a), len(b))
    ap = _pad_ver(a, m)
    bp = _pad_ver(b, m)
    return -1 if ap < bp else (1 if ap > bp else 0)


def _expand_compatible_release(ver_raw: str) -> list[tuple[str, str]]:
    if ".*" in ver_raw:
        raise _UnsupportedSpecifierError(f"invalid wildcard in ~= specifier: '{ver_raw}'")
    parts = _parse_ver_tuple(ver_raw)
    if len(parts) < 2:
        raise _UnsupportedSpecifierError(f"~= requires at least major.minor: '{ver_raw}'")
    upper_parts = list(parts[:-1])
    upper_parts[-1] += 1
    upper_str = ".".join(str(p) for p in upper_parts)
    return [(">=", ver_raw), ("<", upper_str)]


def _parse_pep440_clauses(spec: str) -> list[tuple[str, str]]:
    clauses: list[tuple[str, str]] = []
    for raw_clause in spec.split(","):
        stripped = raw_clause.strip()
        if not stripped:
            continue
        match = _SPECIFIER_TOKEN_RE.fullmatch(stripped)
        if not match:
            raise _UnsupportedSpecifierError(f"unsupported or invalid PEP 440 specifier clause: '{stripped}'")
        op, ver_raw = match.group(1), match.group(2)
        if op == "~=":
            clauses.extend(_expand_compatible_release(ver_raw))
        elif op == "==" and ver_raw.endswith(".*"):
            prefix = ver_raw[:-2]
            parts = _parse_ver_tuple(prefix)
            upper_parts = list(parts)
            upper_parts[-1] += 1
            clauses.append((">=", prefix))
            clauses.append(("<", ".".join(str(p) for p in upper_parts)))
        else:
            _parse_ver_tuple(ver_raw[:-2] if ver_raw.endswith(".*") else ver_raw)
            clauses.append((op, ver_raw))
    return clauses


def _specifiers_conflict(spec_a: str, spec_b: str) -> bool:
    """Detect incompatible PEP 440 specifier pairs; raises _UnsupportedSpecifierError if unparseable."""
    a = spec_a.strip()
    b = spec_b.strip()
    if not a or not b or a == b:
        return False

    clauses = _parse_pep440_clauses(a) + _parse_pep440_clauses(b)
    lower_bounds: list[tuple[tuple[int, ...], bool]] = []  # (ver, inclusive)
    upper_bounds: list[tuple[tuple[int, ...], bool]] = []  # (ver, inclusive)
    exact_pins: list[tuple[int, ...]] = []
    not_equals: list[tuple[int, ...]] = []
    wildcard_not_equals: list[tuple[int, ...]] = []

    for op, ver_raw in clauses:
        if op == "!=" and ver_raw.endswith(".*"):
            wildcard_not_equals.append(_parse_ver_tuple(ver_raw[:-2]))
            continue
        if ver_raw.endswith(".*"):
            raise _UnsupportedSpecifierError(f"unsupported wildcard operator '{op}{ver_raw}'")
        ver = _parse_ver_tuple(ver_raw)
        if op in {"==", "==="}:
            exact_pins.append(ver)
        elif op == "!=":
            not_equals.append(ver)
        elif op == ">=":
            lower_bounds.append((ver, True))
        elif op == ">":
            lower_bounds.append((ver, False))
        elif op == "<=":
            upper_bounds.append((ver, True))
        elif op == "<":
            upper_bounds.append((ver, False))

    # Multiple distinct exact pins conflict
    if len(exact_pins) > 1:
        first = exact_pins[0]
        if any(_cmp_ver(first, other) != 0 for other in exact_pins[1:]):
            return True

    # Exact pins vs bounds / != / !=.*
    for pin in exact_pins:
        for lo, lo_inc in lower_bounds:
            c = _cmp_ver(pin, lo)
            if c < 0 or (c == 0 and not lo_inc):
                return True
        for hi, hi_inc in upper_bounds:
            c = _cmp_ver(pin, hi)
            if c > 0 or (c == 0 and not hi_inc):
                return True
        for ne in not_equals:
            if _cmp_ver(pin, ne) == 0:
                return True
        for wne in wildcard_not_equals:
            if len(pin) >= len(wne) and pin[: len(wne)] == wne:
                return True

    # Disjoint lower vs upper bounds (including >=2.0 vs <2.0 and >2.0 vs <=2.0)
    for lo, lo_inc in lower_bounds:
        for hi, hi_inc in upper_bounds:
            c = _cmp_ver(lo, hi)
            if c > 0 or (c == 0 and not (lo_inc and hi_inc)):
                return True

    return False


class PythonDependencyManifestParser:
    """Static, non-executing parser for Python dependency manifests and lockfiles."""

    def parse(
        self,
        workspace_path: Path,
        *,
        target_platform: TargetPlatformProfile | None = None,
        include_test_deps: bool = True,
        infer_ast_dependencies: bool = True,
    ) -> ParsedDependencyManifest:
        root = workspace_path.resolve()
        platform = target_platform or TargetPlatformProfile()

        manifests_found: list[str] = []
        lockfiles_found: list[str] = []
        lockfile_hashes: dict[str, str] = {}
        runtime_deps: list[DependencySpec] = []
        test_deps: list[DependencySpec] = []
        dev_deps: list[DependencySpec] = []
        conflicts: list[ManifestDiagnostic] = []
        unsupported: list[ManifestDiagnostic] = []
        warnings: list[ManifestDiagnostic] = []
        requires_python: str | None = None

        if not root.exists() or not root.is_dir():
            return ParsedDependencyManifest()

        # 1. requirements.txt and requirements*.txt
        req_files = self._discover_requirements_files(root)
        visited_reqs: set[str] = set()
        for rel_req in req_files:
            manifests_found.append(rel_req)
            group: DependencyGroup = (
                "test"
                if "test" in Path(rel_req).name.lower()
                else ("dev" if "dev" in Path(rel_req).name.lower() else "runtime")
            )
            self._parse_requirements_file(
                root,
                rel_req,
                group=group,
                platform=platform,
                visited=visited_reqs,
                runtime_deps=runtime_deps,
                test_deps=test_deps,
                dev_deps=dev_deps,
                unsupported=unsupported,
                warnings=warnings,
            )

        # 2. pyproject.toml
        pyproject_data: dict[str, object] = {}
        if self._is_safe_file(root, "pyproject.toml"):
            manifests_found.append("pyproject.toml")
            raw = self._read_safe_text(root, "pyproject.toml")
            if raw is not None:
                try:
                    loaded = tomllib.loads(raw)
                    if isinstance(loaded, dict):
                        pyproject_data = loaded
                except tomllib.TOMLDecodeError as error:
                    unsupported.append(
                        ManifestDiagnostic(
                            code="malformed_manifest",
                            severity="blocking",
                            message=f"Malformed pyproject.toml: {error}",
                            manifest_path="pyproject.toml",
                        )
                    )
            if pyproject_data:
                req_py = self._parse_pyproject(
                    pyproject_data,
                    platform=platform,
                    runtime_deps=runtime_deps,
                    test_deps=test_deps,
                    dev_deps=dev_deps,
                    unsupported=unsupported,
                )
                if req_py:
                    requires_python = req_py

        # 3. setup.cfg
        if self._is_safe_file(root, "setup.cfg"):
            manifests_found.append("setup.cfg")
            cfg_text = self._read_safe_text(root, "setup.cfg")
            if cfg_text is not None:
                req_py_cfg = self._parse_setup_cfg(
                    cfg_text,
                    platform=platform,
                    runtime_deps=runtime_deps,
                    test_deps=test_deps,
                    dev_deps=dev_deps,
                    unsupported=unsupported,
                )
                if req_py_cfg and requires_python is None:
                    requires_python = req_py_cfg

        # 4. setup.py (AST only, NEVER executed)
        if self._is_safe_file(root, "setup.py"):
            manifests_found.append("setup.py")
            setup_text = self._read_safe_text(root, "setup.py")
            if setup_text is not None:
                req_py_setup = self._parse_setup_py_ast(
                    setup_text,
                    platform=platform,
                    runtime_deps=runtime_deps,
                    test_deps=test_deps,
                    dev_deps=dev_deps,
                    unsupported=unsupported,
                )
                if req_py_setup and requires_python is None:
                    requires_python = req_py_setup

        # 5. Pipfile
        pipfile_data: dict[str, object] = {}
        if self._is_safe_file(root, "Pipfile"):
            manifests_found.append("Pipfile")
            pipfile_text = self._read_safe_text(root, "Pipfile")
            if pipfile_text is not None:
                try:
                    loaded_pf = tomllib.loads(pipfile_text)
                    if isinstance(loaded_pf, dict):
                        pipfile_data = loaded_pf
                except tomllib.TOMLDecodeError as error:
                    unsupported.append(
                        ManifestDiagnostic(
                            code="malformed_manifest",
                            severity="blocking",
                            message=f"Malformed Pipfile: {error}",
                            manifest_path="Pipfile",
                        )
                    )
            if pipfile_data:
                self._parse_pipfile(
                    pipfile_data,
                    platform=platform,
                    runtime_deps=runtime_deps,
                    dev_deps=dev_deps,
                    unsupported=unsupported,
                )

        # 6. Lockfiles: uv.lock, poetry.lock, Pipfile.lock
        locked_runtime: list[DependencySpec] = []
        locked_test: list[DependencySpec] = []
        has_lockfile = False

        if self._is_safe_file(root, "uv.lock"):
            has_lockfile = True
            lockfiles_found.append("uv.lock")
            uv_text = self._read_safe_text(root, "uv.lock")
            if uv_text is not None:
                lockfile_hashes["uv.lock"] = hashlib.sha256(uv_text.encode("utf-8")).hexdigest()
                self._parse_uv_lock(
                    uv_text,
                    pyproject_data=pyproject_data,
                    platform=platform,
                    include_test_deps=include_test_deps,
                    locked_runtime=locked_runtime,
                    locked_test=locked_test,
                    conflicts=conflicts,
                    unsupported=unsupported,
                )

        if self._is_safe_file(root, "poetry.lock"):
            has_lockfile = True
            lockfiles_found.append("poetry.lock")
            poetry_text = self._read_safe_text(root, "poetry.lock")
            if poetry_text is not None:
                lockfile_hashes["poetry.lock"] = hashlib.sha256(poetry_text.encode("utf-8")).hexdigest()
                self._parse_poetry_lock(
                    poetry_text,
                    pyproject_data=pyproject_data,
                    platform=platform,
                    include_test_deps=include_test_deps,
                    locked_runtime=locked_runtime,
                    locked_test=locked_test,
                    conflicts=conflicts,
                    unsupported=unsupported,
                )

        if self._is_safe_file(root, "Pipfile.lock"):
            has_lockfile = True
            lockfiles_found.append("Pipfile.lock")
            pfl_text = self._read_safe_text(root, "Pipfile.lock")
            if pfl_text is not None:
                lockfile_hashes["Pipfile.lock"] = hashlib.sha256(pfl_text.encode("utf-8")).hexdigest()
                self._parse_pipfile_lock(
                    pfl_text,
                    pipfile_data=pipfile_data,
                    platform=platform,
                    include_test_deps=include_test_deps,
                    locked_runtime=locked_runtime,
                    locked_test=locked_test,
                    conflicts=conflicts,
                    unsupported=unsupported,
                )

        # Check requires-python compatibility against target container Python
        if requires_python and not _check_python_requires(requires_python, platform.python_version):
            unsupported.append(
                ManifestDiagnostic(
                    code="incompatible_python_version",
                    severity="blocking",
                    message=(
                        f"Repository requires Python '{requires_python}', which is incompatible with "
                        f"target container Python {platform.python_version}."
                    ),
                )
            )

        # Detect conflicts across standalone manifests (and across active runtime+test deps)
        effective_runtime = tuple(locked_runtime) if has_lockfile and locked_runtime else tuple(runtime_deps)
        effective_test = tuple(locked_test) if has_lockfile and (locked_test or not include_test_deps) else tuple(test_deps)
        if not has_lockfile:
            self._detect_conflicts(runtime_deps + test_deps, conflicts, unsupported)
        else:
            # Also ensure standalone requirements.txt doesn't conflict with lockfile
            self._detect_conflicts(list(effective_runtime) + list(effective_test) + [
                d for d in (runtime_deps + test_deps) if d.source_manifest.startswith("requirements")
            ], conflicts, unsupported)

        ast_result: AstDependencyDiscoveryResult | None = None
        undeclared_imports: list[DiscoveredImport] = []
        unresolved_imports: tuple[DiscoveredImport, ...] = ()
        inferred_dependencies_used = False

        if infer_ast_dependencies:
            ast_result = discover_ast_imports(root)
            unresolved_imports = ast_result.unresolved_imports
            for unres in unresolved_imports:
                warnings.append(
                    ManifestDiagnostic(
                        code="unresolved_ast_import",
                        severity="warning",
                        message=(
                            f"Unmapped Python import '{unres.module_name}' at "
                            f"{unres.source_file}:{unres.line} requires human review."
                        ),
                        manifest_path=unres.source_file,
                    )
                )

            declared_names = {
                d.normalized_name
                for d in (*effective_runtime, *effective_test, *dev_deps)
            }
            grouped_mapped: dict[str, list[DiscoveredImport]] = {}
            for imp in ast_result.imports:
                if imp.classification != "third_party_mapped" or not imp.distribution_name:
                    continue
                norm = normalize_package_name(imp.distribution_name)
                grouped_mapped.setdefault(norm, []).append(imp)

            has_declared_deps = bool(effective_runtime or effective_test or dev_deps)
            if has_declared_deps:
                for norm, imps in sorted(grouped_mapped.items()):
                    if norm not in declared_names:
                        undeclared_imports.extend(imps)
                        first = imps[0]
                        warnings.append(
                            ManifestDiagnostic(
                                code="undeclared_ast_import",
                                severity="warning",
                                message=(
                                    f"AST import '{first.module_name}' (distribution '{first.distribution_name}') "
                                    f"at {first.source_file}:{first.line} is not declared in manifests."
                                ),
                                manifest_path=first.source_file,
                            )
                        )
            else:
                inferred_rt: list[DependencySpec] = []
                inferred_tst: list[DependencySpec] = []
                for norm, imps in sorted(grouped_mapped.items()):
                    dist_name = imps[0].distribution_name or norm
                    evidence = tuple(
                        dict.fromkeys(f"{imp.source_file}:{imp.line}" for imp in imps)
                    )
                    group: DependencyGroup = (
                        "runtime"
                        if any(imp.location == "production" for imp in imps)
                        else "test"
                    )
                    spec = DependencySpec(
                        name=dist_name,
                        normalized_name=norm,
                        specifier="",
                        group=group,
                        source_manifest="ast-inference",
                        provenance="ast_inference",
                        import_evidence=evidence,
                    )
                    if group == "runtime":
                        inferred_rt.append(spec)
                    else:
                        inferred_tst.append(spec)
                if inferred_rt or inferred_tst:
                    effective_runtime = tuple(inferred_rt)
                    effective_test = tuple(inferred_tst)
                    inferred_dependencies_used = True

        resolved_lines = self._format_resolved_requirements(
            effective_runtime + (effective_test if include_test_deps else ()),
            conflicts,
            unsupported,
        )

        return ParsedDependencyManifest(
            manifests_found=tuple(dict.fromkeys(manifests_found)),
            lockfiles_found=tuple(dict.fromkeys(lockfiles_found)),
            lockfile_hashes=lockfile_hashes,
            requires_python=requires_python,
            runtime_deps=effective_runtime,
            test_deps=effective_test,
            dev_deps=tuple(dev_deps),
            resolved_requirements=resolved_lines,
            conflicts=tuple(conflicts),
            unsupported_diagnostics=tuple(unsupported),
            warnings=tuple(warnings),
            is_provisionable=not conflicts and not unsupported,
            has_external_dependencies=bool(effective_runtime or effective_test),
            ast_discovery=ast_result,
            undeclared_imports=tuple(undeclared_imports),
            unresolved_imports=unresolved_imports,
            inferred_dependencies_used=inferred_dependencies_used,
        )

    @staticmethod
    def _is_safe_file(root: Path, rel_path: str) -> bool:
        candidate = root / rel_path
        if not candidate.exists() or candidate.is_symlink() or not candidate.is_file():
            return False
        try:
            resolved = candidate.resolve()
            resolved.relative_to(root)
            return resolved.stat().st_size <= _MAX_MANIFEST_BYTES
        except (OSError, ValueError):
            return False

    @classmethod
    def _read_safe_text(cls, root: Path, rel_path: str) -> str | None:
        if not cls._is_safe_file(root, rel_path):
            return None
        try:
            return (root / rel_path).resolve().read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    @classmethod
    def _discover_requirements_files(cls, root: Path) -> list[str]:
        found: list[str] = []
        try:
            entries = sorted(os.listdir(root))
        except OSError:
            return found
        for name in entries:
            if name == "requirements.txt" or (name.startswith("requirements") and name.endswith(".txt")):
                if cls._is_safe_file(root, name):
                    found.append(name)
        return found

    def _parse_requirements_file(
        self,
        root: Path,
        rel_path: str,
        *,
        group: DependencyGroup,
        platform: TargetPlatformProfile,
        visited: set[str],
        runtime_deps: list[DependencySpec],
        test_deps: list[DependencySpec],
        dev_deps: list[DependencySpec],
        unsupported: list[ManifestDiagnostic],
        warnings: list[ManifestDiagnostic],
        depth: int = 0,
    ) -> None:
        norm_rel = posixpath.normpath(rel_path)
        if norm_rel in visited:
            return
        if depth > _MAX_INCLUDE_DEPTH:
            unsupported.append(
                ManifestDiagnostic(
                    code="unsupported_dependency_source",
                    severity="blocking",
                    message=f"Maximum recursive requirements include depth ({_MAX_INCLUDE_DEPTH}) exceeded at {norm_rel}.",
                    manifest_path=norm_rel,
                )
            )
            return
        visited.add(norm_rel)
        text = self._read_safe_text(root, norm_rel)
        if text is None:
            return
        if not text.strip():
            warnings.append(
                ManifestDiagnostic(
                    code="empty_manifest",
                    severity="warning",
                    message=f"{norm_rel} is present but empty.",
                    manifest_path=norm_rel,
                )
            )
            return

        target_list = runtime_deps if group == "runtime" else (test_deps if group == "test" else dev_deps)
        base_dir = posixpath.dirname(norm_rel)
        for raw_line in text.splitlines():
            line = raw_line.split(" #", 1)[0].strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(("-r ", "--requirement ")):
                inc_raw = line.split(None, 1)[1].strip()
                joined = posixpath.join(base_dir, inc_raw) if base_dir else inc_raw
                inc_norm = posixpath.normpath(joined)
                if (
                    Path(inc_raw).is_absolute()
                    or inc_norm == "."
                    or inc_norm.startswith("..")
                    or not self._is_safe_file(root, inc_norm)
                ):
                    unsupported.append(
                        ManifestDiagnostic(
                            code="unsupported_dependency_source",
                            severity="blocking",
                            message=f"Unsafe or missing requirement include '{inc_raw}' in {norm_rel}.",
                            manifest_path=norm_rel,
                        )
                    )
                    continue
                self._parse_requirements_file(
                    root,
                    inc_norm,
                    group=group,
                    platform=platform,
                    visited=visited,
                    runtime_deps=runtime_deps,
                    test_deps=test_deps,
                    dev_deps=dev_deps,
                    unsupported=unsupported,
                    warnings=warnings,
                    depth=depth + 1,
                )
                continue
            if line.startswith(("-e ", "--editable ", "-f ", "--find-links", "--extra-index-url", "--index-url")):
                if line.startswith("--index-url"):
                    idx_url = line.split(None, 1)[1].strip() if " " in line else ""
                    if any(host in idx_url for host in _ALLOWED_PYPI_HOSTS):
                        continue
                unsupported.append(
                    ManifestDiagnostic(
                        code="unsupported_dependency_source",
                        severity="blocking",
                        message=f"Unsupported pip option or custom index in {norm_rel}: {line[:80]}",
                        manifest_path=norm_rel,
                    )
                )
                continue

            spec = self._parse_pep508_line(line, group=group, source_manifest=norm_rel, platform=platform, unsupported=unsupported)
            if spec is not None:
                target_list.append(spec)

    def _parse_pep508_line(
        self,
        raw_line: str,
        *,
        group: DependencyGroup,
        source_manifest: str,
        platform: TargetPlatformProfile,
        unsupported: list[ManifestDiagnostic],
    ) -> DependencySpec | None:
        line = raw_line.strip()
        if not line:
            return None

        # Reject VCS, URLs, and local filesystem paths
        lower = line.lower()
        if (
            lower.startswith(_VCS_PREFIXES)
            or lower.startswith(_URL_PREFIXES)
            or line.startswith(("./", "../", "/"))
            or " @ " in line
        ):
            unsupported.append(
                ManifestDiagnostic(
                    code="unsupported_dependency_source",
                    severity="blocking",
                    message=f"VCS, direct URL, or local path dependency is unsupported in {source_manifest}: {line[:80]}",
                    manifest_path=source_manifest,
                )
            )
            return None

        marker: str | None = None
        req_part = line
        if ";" in line:
            req_part, marker = _REQ_SPLIT_MARKER_RE.split(line, maxsplit=1)
            try:
                if not evaluate_pep508_marker(marker, platform):
                    return None
            except _MarkerEvalError as error:
                unsupported.append(
                    ManifestDiagnostic(
                        code="unsupported_lockfile_feature",
                        severity="blocking",
                        message=f"Cannot evaluate marker in {source_manifest}: {error}",
                        manifest_path=source_manifest,
                    )
                )
                return None

        name_match = _DEP_NAME_RE.match(req_part)
        if not name_match:
            unsupported.append(
                ManifestDiagnostic(
                    code="malformed_manifest",
                    severity="blocking",
                    message=f"Malformed dependency specifier in {source_manifest}: {line[:80]}",
                    manifest_path=source_manifest,
                )
            )
            return None

        name = name_match.group(1)
        rest = req_part[name_match.end():].strip()
        extras: tuple[str, ...] = ()
        if rest.startswith("["):
            end_bracket = rest.find("]")
            if end_bracket == -1:
                unsupported.append(
                    ManifestDiagnostic(
                        code="malformed_manifest",
                        severity="blocking",
                        message=f"Malformed extras in {source_manifest}: {line[:80]}",
                        manifest_path=source_manifest,
                    )
                )
                return None
            extras_raw = rest[1:end_bracket]
            extras = tuple(sorted(e.strip().lower() for e in extras_raw.split(",") if e.strip()))
            rest = rest[end_bracket + 1:].strip()

        if rest:
            try:
                _parse_pep440_clauses(rest)
            except _UnsupportedSpecifierError as error:
                unsupported.append(
                    ManifestDiagnostic(
                        code="unsupported_specifier",
                        severity="blocking",
                        message=f"Unsupported PEP 440 specifier for '{name}' in {source_manifest}: {error}",
                        manifest_path=source_manifest,
                    )
                )
                return None

        return DependencySpec(
            name=name,
            normalized_name=normalize_package_name(name),
            specifier=rest,
            extras=extras,
            marker=marker,
            group=group,
            source_manifest=source_manifest,
        )

    def _parse_pyproject(
        self,
        data: dict[str, object],
        *,
        platform: TargetPlatformProfile,
        runtime_deps: list[DependencySpec],
        test_deps: list[DependencySpec],
        dev_deps: list[DependencySpec],
        unsupported: list[ManifestDiagnostic],
    ) -> str | None:
        requires_python: str | None = None
        project = data.get("project")
        if isinstance(project, dict):
            rp = project.get("requires-python")
            if isinstance(rp, str) and rp.strip():
                requires_python = rp.strip()
            for item in project.get("dependencies", []) or []:
                if isinstance(item, str):
                    spec = self._parse_pep508_line(
                        item, group="runtime", source_manifest="pyproject.toml", platform=platform, unsupported=unsupported
                    )
                    if spec is not None:
                        runtime_deps.append(spec)
            opt = project.get("optional-dependencies")
            if isinstance(opt, dict):
                for group_name, items in opt.items():
                    if not isinstance(items, list):
                        continue
                    grp: DependencyGroup = "test" if str(group_name).lower() in _TEST_EXTRA_NAMES else "dev"
                    target = test_deps if grp == "test" else dev_deps
                    for item in items:
                        if isinstance(item, str):
                            spec = self._parse_pep508_line(
                                item, group=grp, source_manifest="pyproject.toml", platform=platform, unsupported=unsupported
                            )
                            if spec is not None:
                                target.append(spec)

        dep_groups = data.get("dependency-groups")
        if isinstance(dep_groups, dict):
            for group_name, items in dep_groups.items():
                if not isinstance(items, list):
                    continue
                grp = "test" if str(group_name).lower() in _TEST_EXTRA_NAMES else "dev"
                target = test_deps if grp == "test" else dev_deps
                for item in items:
                    if isinstance(item, str):
                        spec = self._parse_pep508_line(
                            item, group=grp, source_manifest="pyproject.toml", platform=platform, unsupported=unsupported
                        )
                        if spec is not None:
                            target.append(spec)

        tool = data.get("tool")
        poetry = tool.get("poetry") if isinstance(tool, dict) else None
        if isinstance(poetry, dict):
            self._parse_poetry_section(
                poetry.get("dependencies"), group="runtime", runtime_deps=runtime_deps, test_deps=test_deps, dev_deps=dev_deps, unsupported=unsupported
            )
            self._parse_poetry_section(
                poetry.get("dev-dependencies"), group="dev", runtime_deps=runtime_deps, test_deps=test_deps, dev_deps=dev_deps, unsupported=unsupported
            )
            groups = poetry.get("group")
            if isinstance(groups, dict):
                for gname, gdata in groups.items():
                    if isinstance(gdata, dict):
                        grp = "test" if str(gname).lower() in _TEST_EXTRA_NAMES else "dev"
                        self._parse_poetry_section(
                            gdata.get("dependencies"),
                            group=grp,
                            runtime_deps=runtime_deps,
                            test_deps=test_deps,
                            dev_deps=dev_deps,
                            unsupported=unsupported,
                        )
        return requires_python

    @staticmethod
    def _parse_poetry_section(
        section: object,
        *,
        group: DependencyGroup,
        runtime_deps: list[DependencySpec],
        test_deps: list[DependencySpec],
        dev_deps: list[DependencySpec],
        unsupported: list[ManifestDiagnostic],
    ) -> None:
        if not isinstance(section, dict):
            return
        target = runtime_deps if group == "runtime" else (test_deps if group == "test" else dev_deps)
        for name, val in section.items():
            if str(name).lower() == "python":
                continue
            spec_str = ""
            extras: tuple[str, ...] = ()
            if isinstance(val, str):
                spec_str = _poetry_caret_to_pep440(val)
            elif isinstance(val, dict):
                if "git" in val or "path" in val or "url" in val:
                    unsupported.append(
                        ManifestDiagnostic(
                            code="unsupported_dependency_source",
                            severity="blocking",
                            message=f"Unsupported git/path/url Poetry dependency '{name}' in pyproject.toml.",
                            manifest_path="pyproject.toml",
                        )
                    )
                    continue
                if isinstance(val.get("version"), str):
                    spec_str = _poetry_caret_to_pep440(str(val["version"]))
                if isinstance(val.get("extras"), list):
                    extras = tuple(sorted(str(e).strip().lower() for e in val["extras"]))
            target.append(
                DependencySpec(
                    name=str(name),
                    normalized_name=normalize_package_name(str(name)),
                    specifier=spec_str,
                    extras=extras,
                    group=group,
                    source_manifest="pyproject.toml",
                )
            )

    def _parse_setup_cfg(
        self,
        cfg_text: str,
        *,
        platform: TargetPlatformProfile,
        runtime_deps: list[DependencySpec],
        test_deps: list[DependencySpec],
        dev_deps: list[DependencySpec],
        unsupported: list[ManifestDiagnostic],
    ) -> str | None:
        parser = configparser.ConfigParser()
        try:
            parser.read_string(cfg_text)
        except configparser.Error as error:
            unsupported.append(
                ManifestDiagnostic(
                    code="malformed_manifest",
                    severity="blocking",
                    message=f"Malformed setup.cfg: {error}",
                    manifest_path="setup.cfg",
                )
            )
            return None

        req_py = parser.get("options", "python_requires", fallback="").strip() or None
        for opt_key, grp in (("install_requires", "runtime"), ("tests_require", "test")):
            raw = parser.get("options", opt_key, fallback="")
            target = runtime_deps if grp == "runtime" else test_deps
            for line in raw.splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    spec = self._parse_pep508_line(
                        stripped, group=grp, source_manifest="setup.cfg", platform=platform, unsupported=unsupported
                    )
                    if spec is not None:
                        target.append(spec)
        if parser.has_section("options.extras_require"):
            for key, raw in parser.items("options.extras_require"):
                grp: DependencyGroup = "test" if key.strip().lower() in _TEST_EXTRA_NAMES else "dev"
                target = test_deps if grp == "test" else dev_deps
                for line in raw.splitlines():
                    stripped = line.strip()
                    if stripped and not stripped.startswith("#"):
                        spec = self._parse_pep508_line(
                            stripped, group=grp, source_manifest="setup.cfg", platform=platform, unsupported=unsupported
                        )
                        if spec is not None:
                            target.append(spec)
        return req_py

    def _parse_setup_py_ast(
        self,
        setup_text: str,
        *,
        platform: TargetPlatformProfile,
        runtime_deps: list[DependencySpec],
        test_deps: list[DependencySpec],
        dev_deps: list[DependencySpec],
        unsupported: list[ManifestDiagnostic],
    ) -> str | None:
        try:
            tree = ast.parse(setup_text)
        except SyntaxError as error:
            unsupported.append(
                ManifestDiagnostic(
                    code="malformed_manifest",
                    severity="blocking",
                    message=f"Malformed setup.py syntax: {error}",
                    manifest_path="setup.py",
                )
            )
            return None

        requires_python: str | None = None
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
            )
            if fn_name != "setup":
                continue
            for kw in node.keywords:
                if kw.arg == "python_requires":
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        requires_python = kw.value.value.strip() or None
                elif kw.arg in {"install_requires", "tests_require"}:
                    grp: DependencyGroup = "runtime" if kw.arg == "install_requires" else "test"
                    target = runtime_deps if grp == "runtime" else test_deps
                    items = _extract_constant_str_list(kw.value)
                    if items is None:
                        unsupported.append(
                            ManifestDiagnostic(
                                code="dynamic_setup_py",
                                severity="blocking",
                                message=f"setup.py '{kw.arg}' uses non-literal/dynamic expressions and cannot be parsed statically.",
                                manifest_path="setup.py",
                            )
                        )
                    else:
                        for item in items:
                            spec = self._parse_pep508_line(
                                item, group=grp, source_manifest="setup.py", platform=platform, unsupported=unsupported
                            )
                            if spec is not None:
                                target.append(spec)
                elif kw.arg == "extras_require":
                    extras_dict = _extract_constant_str_dict(kw.value)
                    if extras_dict is None:
                        unsupported.append(
                            ManifestDiagnostic(
                                code="dynamic_setup_py",
                                severity="blocking",
                                message="setup.py 'extras_require' uses non-literal/dynamic expressions.",
                                manifest_path="setup.py",
                            )
                        )
                    else:
                        for key, items in extras_dict.items():
                            grp = "test" if key.strip().lower() in _TEST_EXTRA_NAMES else "dev"
                            target = test_deps if grp == "test" else dev_deps
                            for item in items:
                                spec = self._parse_pep508_line(
                                    item, group=grp, source_manifest="setup.py", platform=platform, unsupported=unsupported
                                )
                                if spec is not None:
                                    target.append(spec)
        return requires_python

    def _parse_pipfile(
        self,
        data: dict[str, object],
        *,
        platform: TargetPlatformProfile,
        runtime_deps: list[DependencySpec],
        dev_deps: list[DependencySpec],
        unsupported: list[ManifestDiagnostic],
    ) -> None:
        for section_key, grp, target in (
            ("packages", "runtime", runtime_deps),
            ("dev-packages", "dev", dev_deps),
        ):
            section = data.get(section_key)
            if not isinstance(section, dict):
                continue
            for name, val in section.items():
                spec_str = ""
                if isinstance(val, str):
                    spec_str = "" if val.strip() == "*" else val.strip()
                elif isinstance(val, dict):
                    if "git" in val or "path" in val or "file" in val or val.get("editable"):
                        unsupported.append(
                            ManifestDiagnostic(
                                code="unsupported_dependency_source",
                                severity="blocking",
                                message=f"Unsupported VCS/path/editable Pipfile entry '{name}'.",
                                manifest_path="Pipfile",
                            )
                        )
                        continue
                    v = val.get("version")
                    if isinstance(v, str):
                        spec_str = "" if v.strip() == "*" else v.strip()
                target.append(
                    DependencySpec(
                        name=str(name),
                        normalized_name=normalize_package_name(str(name)),
                        specifier=spec_str,
                        group=grp,  # type: ignore[arg-type]
                        source_manifest="Pipfile",
                    )
                )

    def _parse_uv_lock(
        self,
        uv_text: str,
        *,
        pyproject_data: dict[str, object],
        platform: TargetPlatformProfile,
        include_test_deps: bool,
        locked_runtime: list[DependencySpec],
        locked_test: list[DependencySpec],
        conflicts: list[ManifestDiagnostic],
        unsupported: list[ManifestDiagnostic],
    ) -> None:
        try:
            lock = tomllib.loads(uv_text)
        except tomllib.TOMLDecodeError as error:
            unsupported.append(
                ManifestDiagnostic(
                    code="malformed_manifest",
                    severity="blocking",
                    message=f"Malformed uv.lock: {error}",
                    manifest_path="uv.lock",
                )
            )
            return

        packages = lock.get("package")
        if not isinstance(packages, list):
            unsupported.append(
                ManifestDiagnostic(
                    code="unsupported_lockfile_feature",
                    severity="blocking",
                    message="uv.lock is missing [[package]] entries.",
                    manifest_path="uv.lock",
                )
            )
            return

        by_name: dict[str, list[dict[str, object]]] = {}
        virtual_roots: list[dict[str, object]] = []
        for pkg in packages:
            if not isinstance(pkg, dict) or not isinstance(pkg.get("name"), str):
                continue
            norm = normalize_package_name(pkg["name"])
            by_name.setdefault(norm, []).append(pkg)
            src = pkg.get("source")
            if isinstance(src, dict) and (src.get("virtual") == "." or src.get("editable") == "."):
                virtual_roots.append(pkg)

        if len(virtual_roots) > 1:
            unsupported.append(
                ManifestDiagnostic(
                    code="unsupported_lockfile_feature",
                    severity="blocking",
                    message="Multi-member workspaces in uv.lock are not supported in Milestone 2A.",
                    manifest_path="uv.lock",
                )
            )
            return

        root_pkg = virtual_roots[0] if virtual_roots else None
        if root_pkg is None:
            proj = pyproject_data.get("project")
            proj_name = proj.get("name") if isinstance(proj, dict) else None
            if isinstance(proj_name, str) and normalize_package_name(proj_name) in by_name:
                root_pkg = by_name[normalize_package_name(proj_name)][0]
        if root_pkg is None:
            unsupported.append(
                ManifestDiagnostic(
                    code="unsupported_lockfile_feature",
                    severity="blocking",
                    message="Cannot identify root package in uv.lock for graph traversal.",
                    manifest_path="uv.lock",
                )
            )
            return

        def _select_uv_candidate(candidates: list[dict[str, object]], target_norm: str) -> dict[str, object] | None:
            matching: list[dict[str, object]] = []
            for cand in candidates:
                cand_marker = cand.get("marker")
                if isinstance(cand_marker, str):
                    try:
                        if not evaluate_pep508_marker(cand_marker, platform):
                            continue
                    except _MarkerEvalError as error:
                        unsupported.append(
                            ManifestDiagnostic(
                                code="unsupported_lockfile_feature",
                                severity="blocking",
                                message=f"Cannot evaluate uv.lock candidate marker for '{target_norm}': {error}",
                                manifest_path="uv.lock",
                            )
                        )
                        return None
                matching.append(cand)
            if not matching:
                return None
            if len(matching) > 1:
                unsupported.append(
                    ManifestDiagnostic(
                        code="unsupported_lockfile_feature",
                        severity="blocking",
                        message=f"Ambiguous uv.lock resolution for '{target_norm}': {len(matching)} candidates match target platform.",
                        manifest_path="uv.lock",
                    )
                )
                return None
            return matching[0]

        def _walk_uv(seed_edges: list[object], grp: DependencyGroup, out: list[DependencySpec]) -> None:
            seen_extras: dict[str, set[str]] = {}
            queue: list[tuple[object, tuple[str, ...]]] = [(e, ()) for e in seed_edges]
            while queue:
                edge, inherited_extras = queue.pop(0)
                if not isinstance(edge, dict) or not isinstance(edge.get("name"), str):
                    continue
                marker = edge.get("marker")
                if isinstance(marker, str):
                    try:
                        if not evaluate_pep508_marker(marker, platform):
                            continue
                    except _MarkerEvalError as error:
                        unsupported.append(
                            ManifestDiagnostic(
                                code="unsupported_lockfile_feature",
                                severity="blocking",
                                message=f"Cannot evaluate uv.lock marker: {error}",
                                manifest_path="uv.lock",
                            )
                        )
                        return
                target_norm = normalize_package_name(edge["name"])
                req_extras: list[str] = list(inherited_extras)
                raw_extra = edge.get("extra")
                if isinstance(raw_extra, str) and raw_extra.strip():
                    req_extras.append(raw_extra.strip().lower())
                elif isinstance(raw_extra, list):
                    req_extras.extend(str(x).strip().lower() for x in raw_extra if str(x).strip())
                req_extras_set = set(req_extras)

                prev_extras = seen_extras.get(target_norm)
                if prev_extras is not None and req_extras_set.issubset(prev_extras):
                    continue

                candidates = by_name.get(target_norm, [])
                if not candidates:
                    continue
                pkg_obj = _select_uv_candidate(candidates, target_norm)
                if pkg_obj is None:
                    return
                src = pkg_obj.get("source")
                if isinstance(src, dict):
                    if "git" in src or "path" in src or "directory" in src or "editable" in src:
                        unsupported.append(
                            ManifestDiagnostic(
                                code="unsupported_dependency_source",
                                severity="blocking",
                                message=f"Unsupported VCS/path/editable source for '{target_norm}' in uv.lock.",
                                manifest_path="uv.lock",
                            )
                        )
                        return
                    reg = src.get("registry")
                    if isinstance(reg, str) and not any(h in reg for h in _ALLOWED_PYPI_HOSTS):
                        unsupported.append(
                            ManifestDiagnostic(
                                code="unsupported_dependency_source",
                                severity="blocking",
                                message=f"Custom registry '{reg}' in uv.lock is unsupported.",
                                manifest_path="uv.lock",
                            )
                        )
                        return
                ver = pkg_obj.get("version")
                if not isinstance(ver, str) or not ver:
                    continue
                if prev_extras is None:
                    seen_extras[target_norm] = set(req_extras_set)
                    hashes = _extract_uv_hashes(pkg_obj)
                    out.append(
                        DependencySpec(
                            name=str(pkg_obj["name"]),
                            normalized_name=target_norm,
                            specifier=f"=={ver}",
                            extras=tuple(sorted(req_extras_set)),
                            marker=marker if isinstance(marker, str) else None,
                            group=grp,
                            source_manifest="uv.lock",
                            hashes=hashes,
                        )
                    )
                    for child_edge in pkg_obj.get("dependencies", []) or []:
                        queue.append((child_edge, ()))
                else:
                    seen_extras[target_norm].update(req_extras_set)

                # Traverse requested optional-dependencies on pkg_obj
                opt_deps = pkg_obj.get("optional-dependencies")
                if isinstance(opt_deps, dict) and req_extras_set:
                    for extra_name in sorted(req_extras_set):
                        for child_edge in opt_deps.get(extra_name, []) or []:
                            queue.append((child_edge, ()))

        rt_edges = list(root_pkg.get("dependencies", []) or [])
        _walk_uv(rt_edges, "runtime", locked_runtime)

        if include_test_deps:
            test_edges: list[object] = []
            for section_key in ("optional-dependencies", "dev-dependencies"):
                sec = root_pkg.get(section_key)
                if isinstance(sec, dict):
                    for k, v in sec.items():
                        if str(k).lower() in _TEST_EXTRA_NAMES and isinstance(v, list):
                            test_edges.extend(v)
            _walk_uv(test_edges, "test", locked_test)

        # Verify pyproject.toml declared runtime/test packages are present in lockfile
        self._verify_lockfile_freshness(
            pyproject_data=pyproject_data,
            locked_names={d.normalized_name for d in locked_runtime + locked_test},
            lockfile_name="uv.lock",
            conflicts=conflicts,
            include_test_deps=include_test_deps,
        )

    def _parse_poetry_lock(
        self,
        poetry_text: str,
        *,
        pyproject_data: dict[str, object],
        platform: TargetPlatformProfile,
        include_test_deps: bool,
        locked_runtime: list[DependencySpec],
        locked_test: list[DependencySpec],
        conflicts: list[ManifestDiagnostic],
        unsupported: list[ManifestDiagnostic],
    ) -> None:
        try:
            lock = tomllib.loads(poetry_text)
        except tomllib.TOMLDecodeError as error:
            unsupported.append(
                ManifestDiagnostic(
                    code="malformed_manifest",
                    severity="blocking",
                    message=f"Malformed poetry.lock: {error}",
                    manifest_path="poetry.lock",
                )
            )
            return

        packages = lock.get("package")
        if not isinstance(packages, list):
            unsupported.append(
                ManifestDiagnostic(
                    code="unsupported_lockfile_feature",
                    severity="blocking",
                    message="poetry.lock is missing [[package]] entries.",
                    manifest_path="poetry.lock",
                )
            )
            return

        by_name: dict[str, list[dict[str, object]]] = {}
        has_group_metadata = False
        for pkg in packages:
            if not isinstance(pkg, dict) or not isinstance(pkg.get("name"), str):
                continue
            if "groups" in pkg or "category" in pkg:
                has_group_metadata = True
            by_name.setdefault(normalize_package_name(pkg["name"]), []).append(pkg)

        if not has_group_metadata:
            unsupported.append(
                ManifestDiagnostic(
                    code="unsupported_lockfile_feature",
                    severity="blocking",
                    message="poetry.lock lacks group/category metadata to separate runtime, test, and dev packages.",
                    manifest_path="poetry.lock",
                )
            )
            return

        # Determine root seeds from pyproject.toml [tool.poetry]
        tool = pyproject_data.get("tool")
        poetry_cfg = tool.get("poetry") if isinstance(tool, dict) else None
        if not isinstance(poetry_cfg, dict):
            unsupported.append(
                ManifestDiagnostic(
                    code="unsupported_lockfile_feature",
                    severity="blocking",
                    message="poetry.lock requires [tool.poetry] in pyproject.toml for graph root resolution.",
                    manifest_path="poetry.lock",
                )
            )
            return

        rt_seeds = _extract_poetry_seeds(poetry_cfg.get("dependencies"))
        test_seeds: list[tuple[str, tuple[str, ...]]] = []
        groups_cfg = poetry_cfg.get("group")
        if isinstance(groups_cfg, dict):
            for gname, gdata in groups_cfg.items():
                if str(gname).lower() in _TEST_EXTRA_NAMES and isinstance(gdata, dict):
                    test_seeds.extend(_extract_poetry_seeds(gdata.get("dependencies")))

        def _select_poetry_candidate(norm: str, grp: DependencyGroup) -> dict[str, object] | None:
            candidates = by_name.get(norm, [])
            if not candidates:
                return None
            target_poetry_group = "main" if grp == "runtime" else "test"
            matching: list[dict[str, object]] = []
            for pkg in candidates:
                pkg_groups = pkg.get("groups")
                if isinstance(pkg_groups, list):
                    norm_groups = {str(g).lower() for g in pkg_groups}
                    if target_poetry_group not in norm_groups and not (grp == "test" and "dev" in norm_groups):
                        continue
                markers = pkg.get("markers")
                if isinstance(markers, str):
                    try:
                        if not evaluate_pep508_marker(markers, platform):
                            continue
                    except _MarkerEvalError as error:
                        unsupported.append(
                            ManifestDiagnostic(
                                code="unsupported_lockfile_feature",
                                severity="blocking",
                                message=f"Cannot evaluate poetry.lock marker: {error}",
                                manifest_path="poetry.lock",
                            )
                        )
                        return None
                matching.append(pkg)
            if not matching:
                return None
            if len(matching) > 1:
                unsupported.append(
                    ManifestDiagnostic(
                        code="unsupported_lockfile_feature",
                        severity="blocking",
                        message=f"Ambiguous poetry.lock resolution for '{norm}': {len(matching)} candidates match target platform/group.",
                        manifest_path="poetry.lock",
                    )
                )
                return None
            return matching[0]

        def _walk_poetry(
            seeds: list[tuple[str, tuple[str, ...]]],
            grp: DependencyGroup,
            out: list[DependencySpec],
        ) -> None:
            seen_extras: dict[str, set[str]] = {}
            queue = list(seeds)
            while queue:
                norm, req_extras = queue.pop(0)
                req_extras_set = set(req_extras)
                prev = seen_extras.get(norm)
                if prev is not None and req_extras_set.issubset(prev):
                    continue
                pkg = _select_poetry_candidate(norm, grp)
                if pkg is None:
                    continue
                src = pkg.get("source")
                if isinstance(src, dict) and src.get("type") in {"git", "directory", "file", "url"}:
                    unsupported.append(
                        ManifestDiagnostic(
                            code="unsupported_dependency_source",
                            severity="blocking",
                            message=f"Unsupported Poetry lockfile source '{src.get('type')}' for '{norm}'.",
                            manifest_path="poetry.lock",
                        )
                    )
                    return
                ver = pkg.get("version")
                if not isinstance(ver, str) or not ver:
                    continue
                markers = pkg.get("markers")
                if prev is None:
                    seen_extras[norm] = set(req_extras_set)
                    hashes = tuple(
                        str(f.get("hash"))
                        for f in (pkg.get("files") or [])
                        if isinstance(f, dict) and isinstance(f.get("hash"), str)
                    )
                    out.append(
                        DependencySpec(
                            name=str(pkg["name"]),
                            normalized_name=norm,
                            specifier=f"=={ver}",
                            extras=tuple(sorted(req_extras_set)),
                            marker=markers if isinstance(markers, str) else None,
                            group=grp,
                            source_manifest="poetry.lock",
                            hashes=hashes,
                        )
                    )
                else:
                    seen_extras[norm].update(req_extras_set)

                deps = pkg.get("dependencies")
                if isinstance(deps, dict):
                    for child_name, child_meta in deps.items():
                        child_norm = normalize_package_name(str(child_name))
                        if isinstance(child_meta, dict):
                            if child_meta.get("optional"):
                                # Traverse optional edge only if enabled by requested extras
                                pkg_extras = pkg.get("extras")
                                enabled = False
                                if isinstance(pkg_extras, dict) and req_extras_set:
                                    for ex in req_extras_set:
                                        ex_list = pkg_extras.get(ex) or []
                                        if any(
                                            normalize_package_name(str(item).split("[", 1)[0].split(" ", 1)[0]) == child_norm
                                            for item in ex_list
                                        ):
                                            enabled = True
                                            break
                                if not enabled:
                                    continue
                            edge_marker = child_meta.get("markers")
                            if isinstance(edge_marker, str):
                                try:
                                    if not evaluate_pep508_marker(edge_marker, platform):
                                        continue
                                except _MarkerEvalError as error:
                                    unsupported.append(
                                        ManifestDiagnostic(
                                            code="unsupported_lockfile_feature",
                                            severity="blocking",
                                            message=f"Cannot evaluate poetry.lock edge marker: {error}",
                                            manifest_path="poetry.lock",
                                        )
                                    )
                                    return
                        queue.append((child_norm, ()))

        _walk_poetry(rt_seeds, "runtime", locked_runtime)
        if include_test_deps:
            _walk_poetry(test_seeds, "test", locked_test)

        all_expected = {name for name, _ in rt_seeds} | ({name for name, _ in test_seeds} if include_test_deps else set())
        locked_names = {d.normalized_name for d in locked_runtime + locked_test}
        missing = sorted(all_expected - locked_names)
        if missing:
            conflicts.append(
                ManifestDiagnostic(
                    code="stale_lockfile",
                    severity="blocking",
                    message="poetry.lock is stale and missing packages declared in pyproject.toml: " + ", ".join(missing),
                    manifest_path="poetry.lock",
                )
            )

    def _parse_pipfile_lock(
        self,
        pfl_text: str,
        *,
        pipfile_data: dict[str, object],
        platform: TargetPlatformProfile,
        include_test_deps: bool,
        locked_runtime: list[DependencySpec],
        locked_test: list[DependencySpec],
        conflicts: list[ManifestDiagnostic],
        unsupported: list[ManifestDiagnostic],
    ) -> None:
        try:
            lock = json.loads(pfl_text)
        except json.JSONDecodeError as error:
            unsupported.append(
                ManifestDiagnostic(
                    code="malformed_manifest",
                    severity="blocking",
                    message=f"Malformed Pipfile.lock: {error}",
                    manifest_path="Pipfile.lock",
                )
            )
            return
        if not isinstance(lock, dict):
            return

        sections: list[tuple[str, DependencyGroup, list[DependencySpec]]] = [("default", "runtime", locked_runtime)]
        if include_test_deps:
            # Per Pipfile.lock rule: include complete develop section when test deps are required
            sections.append(("develop", "test", locked_test))

        for sec_name, grp, out in sections:
            sec = lock.get(sec_name)
            if not isinstance(sec, dict):
                continue
            for pkg_name, entry in sec.items():
                if not isinstance(entry, dict):
                    continue
                if "git" in entry or "path" in entry or "file" in entry or entry.get("editable"):
                    unsupported.append(
                        ManifestDiagnostic(
                            code="unsupported_dependency_source",
                            severity="blocking",
                            message=f"Unsupported VCS/path/editable entry '{pkg_name}' in Pipfile.lock ({sec_name}).",
                            manifest_path="Pipfile.lock",
                        )
                    )
                    return
                markers = entry.get("markers")
                if isinstance(markers, str):
                    try:
                        if not evaluate_pep508_marker(markers, platform):
                            continue
                    except _MarkerEvalError as error:
                        unsupported.append(
                            ManifestDiagnostic(
                                code="unsupported_lockfile_feature",
                                severity="blocking",
                                message=f"Cannot evaluate Pipfile.lock marker: {error}",
                                manifest_path="Pipfile.lock",
                            )
                        )
                        return
                ver = entry.get("version")
                spec_str = ver if isinstance(ver, str) else ""
                hashes = tuple(str(h) for h in (entry.get("hashes") or []) if isinstance(h, str))
                out.append(
                    DependencySpec(
                        name=str(pkg_name),
                        normalized_name=normalize_package_name(str(pkg_name)),
                        specifier=spec_str,
                        marker=markers if isinstance(markers, str) else None,
                        group=grp,
                        source_manifest="Pipfile.lock",
                        hashes=hashes,
                    )
                )

        # Freshness check vs Pipfile
        expected_rt = {
            normalize_package_name(k)
            for k in (pipfile_data.get("packages") or {})
            if isinstance(pipfile_data.get("packages"), dict)
        }
        locked_names = {d.normalized_name for d in locked_runtime}
        missing_rt = sorted(expected_rt - locked_names)
        if missing_rt:
            conflicts.append(
                ManifestDiagnostic(
                    code="stale_lockfile",
                    severity="blocking",
                    message="Pipfile.lock is stale and missing Pipfile packages: " + ", ".join(missing_rt),
                    manifest_path="Pipfile.lock",
                )
            )

    def _verify_lockfile_freshness(
        self,
        *,
        pyproject_data: dict[str, object],
        locked_names: set[str],
        lockfile_name: str,
        conflicts: list[ManifestDiagnostic],
        include_test_deps: bool,
    ) -> None:
        project = pyproject_data.get("project")
        if not isinstance(project, dict):
            return
        expected: set[str] = set()
        for item in project.get("dependencies", []) or []:
            if isinstance(item, str):
                m = _DEP_NAME_RE.match(item)
                if m:
                    expected.add(normalize_package_name(m.group(1)))
        if include_test_deps:
            opt = project.get("optional-dependencies")
            if isinstance(opt, dict):
                for k, items in opt.items():
                    if str(k).lower() in _TEST_EXTRA_NAMES and isinstance(items, list):
                        for item in items:
                            if isinstance(item, str):
                                m = _DEP_NAME_RE.match(item)
                                if m:
                                    expected.add(normalize_package_name(m.group(1)))
        missing = sorted(expected - locked_names)
        if missing:
            conflicts.append(
                ManifestDiagnostic(
                    code="stale_lockfile",
                    severity="blocking",
                    message=f"{lockfile_name} is stale and missing pyproject.toml dependencies: " + ", ".join(missing),
                    manifest_path=lockfile_name,
                )
            )

    @staticmethod
    def _detect_conflicts(
        specs: list[DependencySpec],
        conflicts: list[ManifestDiagnostic],
        unsupported: list[ManifestDiagnostic] | None = None,
    ) -> None:
        by_name: dict[str, list[DependencySpec]] = {}
        for spec in specs:
            by_name.setdefault(spec.normalized_name, []).append(spec)
        for norm, group_specs in sorted(by_name.items()):
            for idx in range(len(group_specs)):
                for jdx in range(idx + 1, len(group_specs)):
                    a = group_specs[idx]
                    b = group_specs[jdx]
                    try:
                        has_conflict = _specifiers_conflict(a.specifier, b.specifier)
                    except _UnsupportedSpecifierError as error:
                        target = unsupported if unsupported is not None else conflicts
                        target.append(
                            ManifestDiagnostic(
                                code="unsupported_specifier",
                                severity="blocking",
                                message=f"Cannot compare specifiers for '{norm}': {error}",
                                manifest_path=b.source_manifest,
                            )
                        )
                        return
                    if has_conflict:
                        conflicts.append(
                            ManifestDiagnostic(
                                code="dependency_conflict",
                                severity="blocking",
                                message=(
                                    f"Conflicting declarations for '{norm}': "
                                    f"'{a.specifier}' ({a.source_manifest}) vs '{b.specifier}' ({b.source_manifest})."
                                ),
                                manifest_path=b.source_manifest,
                            )
                        )
                        return

    @staticmethod
    def _format_resolved_requirements(
        specs: tuple[DependencySpec, ...],
        conflicts: list[ManifestDiagnostic],
        unsupported: list[ManifestDiagnostic],
    ) -> tuple[str, ...]:
        grouped: dict[str, list[DependencySpec]] = {}
        for spec in specs:
            grouped.setdefault(spec.normalized_name, []).append(spec)
        lines: list[str] = []
        for norm in sorted(grouped):
            items = grouped[norm]
            merged_extras = tuple(sorted({e for s in items for e in s.extras}))
            unique_specs = list(dict.fromkeys(s.specifier.strip() for s in items if s.specifier.strip()))
            unique_markers = list(dict.fromkeys(s.marker.strip() for s in items if s.marker and s.marker.strip()))

            if len(unique_markers) > 1:
                conflicts.append(
                    ManifestDiagnostic(
                        code="dependency_conflict",
                        severity="blocking",
                        message=f"Conflicting platform markers for '{norm}': {', '.join(unique_markers)}.",
                        manifest_path=items[-1].source_manifest,
                    )
                )
                continue

            combined_spec = ""
            if len(unique_specs) == 1:
                combined_spec = unique_specs[0]
            elif len(unique_specs) > 1:
                try:
                    for i in range(len(unique_specs)):
                        for j in range(i + 1, len(unique_specs)):
                            if _specifiers_conflict(unique_specs[i], unique_specs[j]):
                                raise ValueError("conflicting specifiers")
                    combined_spec = ",".join(unique_specs)
                except _UnsupportedSpecifierError as error:
                    unsupported.append(
                        ManifestDiagnostic(
                            code="unsupported_specifier",
                            severity="blocking",
                            message=f"Cannot combine specifiers for '{norm}': {error}",
                            manifest_path=items[-1].source_manifest,
                        )
                    )
                    continue
                except ValueError:
                    continue

            extras_part = f"[{','.join(merged_extras)}]" if merged_extras else ""
            marker_part = f"; {unique_markers[0]}" if unique_markers else ""
            lines.append(f"{norm}{extras_part}{combined_spec}{marker_part}")
        return tuple(lines)


def _extract_poetry_seeds(section: object) -> list[tuple[str, tuple[str, ...]]]:
    if not isinstance(section, dict):
        return []
    seeds: list[tuple[str, tuple[str, ...]]] = []
    for name, val in section.items():
        if str(name).lower() == "python":
            continue
        extras: tuple[str, ...] = ()
        if isinstance(val, dict) and isinstance(val.get("extras"), list):
            extras = tuple(sorted(str(e).strip().lower() for e in val["extras"] if str(e).strip()))
        seeds.append((normalize_package_name(str(name)), extras))
    return seeds


def _poetry_caret_to_pep440(raw: str) -> str:
    stripped = raw.strip()
    if not stripped or stripped == "*":
        return ""
    if stripped.startswith("^"):
        return f">={stripped[1:]}"
    if stripped.startswith("~"):
        return f"~={stripped[1:]}"
    return stripped


def _extract_uv_hashes(pkg_obj: dict[str, object]) -> tuple[str, ...]:
    hashes: list[str] = []
    sdist = pkg_obj.get("sdist")
    if isinstance(sdist, dict) and isinstance(sdist.get("hash"), str):
        hashes.append(sdist["hash"])
    for whl in pkg_obj.get("wheels", []) or []:
        if isinstance(whl, dict) and isinstance(whl.get("hash"), str):
            hashes.append(whl["hash"])
    return tuple(dict.fromkeys(hashes))


def _extract_constant_str_list(node: ast.AST) -> list[str] | None:
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    out: list[str] = []
    for elt in node.elts:
        if not isinstance(elt, ast.Constant) or not isinstance(elt.value, str):
            return None
        out.append(elt.value)
    return out


def _extract_constant_str_dict(node: ast.AST) -> dict[str, list[str]] | None:
    if not isinstance(node, ast.Dict):
        return None
    out: dict[str, list[str]] = {}
    for k, v in zip(node.keys, node.values):
        if not isinstance(k, ast.Constant) or not isinstance(k.value, str):
            return None
        vals = _extract_constant_str_list(v)
        if vals is None:
            return None
        out[k.value] = vals
    return out
