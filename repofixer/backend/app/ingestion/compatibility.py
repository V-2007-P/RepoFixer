"""Read-only, non-executing repository profiling and compatibility assessment."""

from __future__ import annotations

import ast
import configparser
import json
import os
import re
import stat
import tempfile
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import DEFAULT_PINNED_PYTHON_IMAGE, INTERNAL_STATE_BASE, resolve_execution_docker_image

OverallCompatibilityStatus = Literal["ready", "partially_supported", "unsupported"]
LanguageCapabilityStatus = Literal["supported", "detection_only", "unsupported"]
CoreCapabilityStatus = Literal["supported", "unsupported"]
ExecutionCapabilityStatus = Literal["supported", "blocked", "unsupported"]

_EXCLUDED_DIRS = frozenset({
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    ".next",
    ".tox",
    ".pytest_cache",
    ".mypy_cache",
})
_MAX_READ_BYTES = 512_000
_MAX_FILES_SCANNED = 5_000
_DEP_NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)")
_TOX_PYTEST_RE = re.compile(r"(?:^|[:\s/])(?:pytest|py\.test)(?:[=<>!~\[\]\s]|$)")

_PYTHON_EXTS = frozenset({".py"})
_JS_EXTS = frozenset({".js", ".jsx", ".mjs", ".cjs"})
_TS_EXTS = frozenset({".ts", ".tsx", ".mts", ".cts"})

_PYTHON_FRAMEWORK_IMPORTS: dict[str, str] = {
    "fastapi": "FastAPI",
    "flask": "Flask",
    "django": "Django",
    "streamlit": "Streamlit",
    "sklearn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "pandas": "pandas",
    "numpy": "NumPy",
    "nltk": "NLTK",
    "torch": "PyTorch",
    "tensorflow": "TensorFlow",
}

_JS_FRAMEWORK_DEPS: dict[str, str] = {
    "next": "Next.js",
    "react": "React",
    "vue": "Vue",
    "express": "Express",
    "fastify": "Fastify",
    "@nestjs/core": "NestJS",
}

_TOP_LEVEL_NETWORK_CALLS = frozenset({
    ("nltk", "download"),
    ("urllib", "request"),
    ("requests", "get"),
    ("requests", "post"),
    ("httpx", "get"),
})


class LanguageDetection(BaseModel):
    """Detected programming language metrics inside a repository."""

    model_config = ConfigDict(frozen=True)

    name: str
    file_count: int = Field(ge=0)
    byte_count: int = Field(ge=0)
    percentage: float = Field(ge=0.0, le=100.0)


class ExecutionRiskIndicator(BaseModel):
    """Static indicator of potential offline/import-time execution risks."""

    model_config = ConfigDict(frozen=True)

    code: str
    severity: Literal["info", "warning", "blocking"]
    message: str
    evidence_path: str | None = None


class RepositoryProfile(BaseModel):
    """Structured, evidence-backed profile of a repository's stack and layout."""

    model_config = ConfigDict(frozen=True)

    languages: tuple[LanguageDetection, ...] = ()
    language_distribution: dict[str, float] = Field(default_factory=dict)
    frameworks: tuple[str, ...] = ()
    dependency_manifests: tuple[str, ...] = ()
    package_managers: tuple[str, ...] = ()
    test_frameworks: tuple[str, ...] = ()
    test_config_files: tuple[str, ...] = ()
    layout_indicators: tuple[str, ...] = ()
    risk_indicators: tuple[ExecutionRiskIndicator, ...] = ()
    confidence: Literal["high", "medium", "low"] = "low"
    evidence: tuple[str, ...] = ()


class CompatibilityReport(BaseModel):
    """Capability-level compatibility assessment prior to Gemini generation."""

    model_config = ConfigDict(frozen=True)

    status: OverallCompatibilityStatus
    language_detection: LanguageCapabilityStatus
    code_analysis: CoreCapabilityStatus
    patch_generation: CoreCapabilityStatus
    test_execution: ExecutionCapabilityStatus
    supported_capabilities: tuple[str, ...] = ()
    unsupported_capabilities: tuple[str, ...] = ()
    missing_requirements: tuple[str, ...] = ()
    m4_ready: bool = False
    detected_execution_strategy: str | None = None
    diagnostics: tuple[str, ...] = ()
    blocking_reasons: tuple[str, ...] = ()
    remediation_hints: tuple[str, ...] = ()


class RepositoryCompatibilityResult(BaseModel):
    """Sanitized compatibility payload combining profile and report."""

    model_config = ConfigDict(frozen=True)

    repository_id: UUID
    commit_sha: str | None = None
    profile: RepositoryProfile
    report: CompatibilityReport
    analyzed_at: datetime


@dataclass(frozen=True, slots=True)
class _ScannedWorkspace:
    root: Path
    files_by_rel: dict[str, int]
    dirs_present: frozenset[str]


@dataclass(frozen=True, slots=True)
class AdapterFindings:
    """Language-specific static findings contributed by a compatibility adapter."""

    language_name: str
    frameworks: tuple[str, ...] = ()
    dependency_manifests: tuple[str, ...] = ()
    package_managers: tuple[str, ...] = ()
    test_frameworks: tuple[str, ...] = ()
    test_config_files: tuple[str, ...] = ()
    layout_indicators: tuple[str, ...] = ()
    risk_indicators: tuple[ExecutionRiskIndicator, ...] = ()
    evidence: tuple[str, ...] = ()
    external_dependencies: tuple[str, ...] = ()
    execution_strategy: str | None = None
    has_tests: bool = False


class LanguageCompatibilityAdapter(Protocol):
    """Extensible static-analysis adapter for a language ecosystem."""

    language_name: str

    def detect(self, workspace: _ScannedWorkspace) -> AdapterFindings | None:
        """Return findings if this language is present, or None."""


def _safe_read_text(root: Path, rel_path: str) -> str | None:
    candidate = root / rel_path
    if not candidate.exists() or candidate.is_symlink() or not candidate.is_file():
        return None
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root)
    except (OSError, ValueError):
        return None
    try:
        if resolved.stat().st_size > _MAX_READ_BYTES:
            return None
        return resolved.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _scan_workspace(workspace_path: Path) -> _ScannedWorkspace:
    root = workspace_path.resolve()
    files_by_rel: dict[str, int] = {}
    dirs_present: set[str] = set()
    if not root.exists() or not root.is_dir():
        return _ScannedWorkspace(root=root, files_by_rel=files_by_rel, dirs_present=frozenset())

    for current_dir, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current = Path(current_dir)
        retained: list[str] = []
        for name in sorted(dirnames):
            child = current / name
            if child.is_symlink() or name in _EXCLUDED_DIRS:
                continue
            try:
                rel_dir = child.relative_to(root).as_posix()
            except ValueError:
                continue
            dirs_present.add(rel_dir)
            retained.append(name)
        dirnames[:] = retained

        for name in sorted(filenames):
            if len(files_by_rel) >= _MAX_FILES_SCANNED:
                break
            if name.startswith("._"):
                continue
            file_path = current / name
            if file_path.is_symlink():
                continue
            try:
                st = file_path.lstat()
                if not stat.S_ISREG(st.st_mode):
                    continue
                rel_file = file_path.relative_to(root).as_posix()
            except (OSError, ValueError):
                continue
            files_by_rel[rel_file] = int(st.st_size)

        if len(files_by_rel) >= _MAX_FILES_SCANNED:
            break

    return _ScannedWorkspace(root=root, files_by_rel=files_by_rel, dirs_present=frozenset(dirs_present))


class PythonCompatibilityAdapter:
    """Static detector for Python projects, manifests, test runners, and offline risks."""

    language_name = "Python"

    def detect(self, workspace: _ScannedWorkspace) -> AdapterFindings | None:
        py_files = [rel for rel in workspace.files_by_rel if Path(rel).suffix.lower() in _PYTHON_EXTS]
        if not py_files:
            return None

        frameworks: set[str] = set()
        manifests: list[str] = []
        pkg_managers: set[str] = set()
        test_frameworks: set[str] = set()
        test_configs: list[str] = []
        layouts: set[str] = {"has_python_files"}
        risks: list[ExecutionRiskIndicator] = []
        evidence: list[str] = [f"{len(py_files)} Python file(s)"]
        external_deps: list[str] = []

        if "src" in workspace.dirs_present:
            layouts.add("src_layout")
        if "tests" in workspace.dirs_present or "test" in workspace.dirs_present:
            layouts.add("tests_dir")

        # Manifests & package managers
        for req_name in ("requirements.txt", "requirements-dev.txt", "requirements-test.txt"):
            if req_name in workspace.files_by_rel:
                manifests.append(req_name)
                pkg_managers.add("pip")
                text = _safe_read_text(workspace.root, req_name)
                if text is not None:
                    if not text.strip():
                        risks.append(
                            ExecutionRiskIndicator(
                                code="empty_manifest",
                                severity="warning",
                                message=f"{req_name} is present but empty.",
                                evidence_path=req_name,
                            )
                        )
                    for line in text.splitlines():
                        stripped = line.strip()
                        if not stripped or stripped.startswith("#") or stripped.startswith("-"):
                            continue
                        match = _DEP_NAME_RE.match(stripped)
                        if match:
                            dep = match.group(1)
                            external_deps.append(dep)
                            fw = _PYTHON_FRAMEWORK_IMPORTS.get(dep.lower())
                            if fw:
                                frameworks.add(fw)

        if "pyproject.toml" in workspace.files_by_rel:
            manifests.append("pyproject.toml")
            text = _safe_read_text(workspace.root, "pyproject.toml")
            if text is not None:
                try:
                    data = tomllib.loads(text)
                except tomllib.TOMLDecodeError:
                    data = {}
                project = data.get("project")
                if isinstance(project, dict):
                    pkg_managers.add("pip")
                    for raw in project.get("dependencies", []) or []:
                        if isinstance(raw, str):
                            m = _DEP_NAME_RE.match(raw)
                            if m:
                                external_deps.append(m.group(1))
                                fw = _PYTHON_FRAMEWORK_IMPORTS.get(m.group(1).lower())
                                if fw:
                                    frameworks.add(fw)
                tool = data.get("tool")
                if isinstance(tool, dict):
                    if "poetry" in tool:
                        pkg_managers.add("poetry")
                    if "uv" in tool:
                        pkg_managers.add("uv")
                    if "pytest" in tool:
                        test_frameworks.add("pytest")
                        test_configs.append("pyproject.toml")
                        evidence.append("[tool.pytest] in pyproject.toml")

        for lock_file, pm in (("uv.lock", "uv"), ("poetry.lock", "poetry"), ("Pipfile", "pipenv")):
            if lock_file in workspace.files_by_rel:
                manifests.append(lock_file)
                pkg_managers.add(pm)

        if "pytest.ini" in workspace.files_by_rel:
            test_frameworks.add("pytest")
            test_configs.append("pytest.ini")
            evidence.append("pytest.ini")

        if "setup.cfg" in workspace.files_by_rel:
            manifests.append("setup.cfg")
            cfg_text = _safe_read_text(workspace.root, "setup.cfg")
            if cfg_text is not None:
                parser = configparser.ConfigParser()
                try:
                    parser.read_string(cfg_text)
                    if parser.has_section("tool:pytest"):
                        test_frameworks.add("pytest")
                        test_configs.append("setup.cfg")
                        evidence.append("[tool:pytest] in setup.cfg")
                    install_req = parser.get("options", "install_requires", fallback="")
                    for line in install_req.splitlines():
                        m = _DEP_NAME_RE.match(line.strip())
                        if m:
                            external_deps.append(m.group(1))
                except configparser.Error:
                    pass

        if "tox.ini" in workspace.files_by_rel:
            tox_text = _safe_read_text(workspace.root, "tox.ini")
            if tox_text is not None and _TOX_PYTEST_RE.search(tox_text):
                test_frameworks.add("pytest")
                test_configs.append("tox.ini")
                evidence.append("pytest in tox.ini")

        # Static AST inspection of Python files (never execute/import)
        test_files: list[str] = []
        for rel in py_files:
            name = Path(rel).name
            is_test_file = (
                name.startswith("test_")
                or name.endswith("_test.py")
                or rel.startswith("tests/")
                or "/tests/" in rel
            )
            if is_test_file:
                test_files.append(rel)

            src = _safe_read_text(workspace.root, rel)
            if src is None:
                continue
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        if top == "pytest" and is_test_file:
                            test_frameworks.add("pytest")
                            evidence.append(f"import pytest in {rel}")
                        elif top == "unittest" and is_test_file:
                            test_frameworks.add("unittest")
                            evidence.append(f"import unittest in {rel}")
                        fw = _PYTHON_FRAMEWORK_IMPORTS.get(top)
                        if fw:
                            frameworks.add(fw)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    if top == "pytest" and is_test_file:
                        test_frameworks.add("pytest")
                        evidence.append(f"from pytest import in {rel}")
                    elif top == "unittest" and is_test_file:
                        test_frameworks.add("unittest")
                        evidence.append(f"from unittest import in {rel}")
                    fw = _PYTHON_FRAMEWORK_IMPORTS.get(top)
                    if fw:
                        frameworks.add(fw)

            # Inspect module top-level statements for import-time side effects
            for stmt in tree.body:
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    call_target = _extract_call_pair(stmt.value.func)
                    if call_target in _TOP_LEVEL_NETWORK_CALLS:
                        risks.append(
                            ExecutionRiskIndicator(
                                code="top_level_network_call",
                                severity="blocking",
                                message=f"Top-level '{call_target[0]}.{call_target[1]}()' executes on import and fails offline.",
                                evidence_path=rel,
                            )
                        )
                    elif call_target == ("st", "set_page_config"):
                        risks.append(
                            ExecutionRiskIndicator(
                                code="top_level_ui_entrypoint",
                                severity="warning",
                                message="Top-level Streamlit UI setup executes on module import.",
                                evidence_path=rel,
                            )
                        )
                elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
                    call_target = _extract_call_pair(stmt.value.func)
                    if call_target == ("pd", "read_csv"):
                        risks.append(
                            ExecutionRiskIndicator(
                                code="top_level_file_io",
                                severity="warning",
                                message="Top-level 'pd.read_csv()' executes on module import.",
                                evidence_path=rel,
                            )
                        )

        if test_files and not test_frameworks:
            test_frameworks.add("unittest")
            evidence.append(f"{len(test_files)} Python test file(s)")
        elif not test_files and not test_frameworks:
            layouts.add("no_test_suite")
            risks.append(
                ExecutionRiskIndicator(
                    code="missing_test_suite",
                    severity="warning",
                    message="No Python test files or test runner configuration detected.",
                )
            )

        filtered_external = sorted({
            dep for dep in external_deps if dep.lower() not in {"pytest", "pip", "setuptools", "wheel"}
        })
        if filtered_external:
            risks.append(
                ExecutionRiskIndicator(
                    code="external_dependencies_declared",
                    severity="blocking",
                    message=(
                        "External Python dependencies declared without an offline wheelhouse: "
                        + ", ".join(filtered_external[:8])
                    ),
                )
            )

        strategy: str | None = None
        if "pytest" in test_frameworks:
            strategy = "pytest"
        elif "unittest" in test_frameworks:
            strategy = "python_unittest" if "tests_dir" in layouts else "python_unittest_root"

        return AdapterFindings(
            language_name=self.language_name,
            frameworks=tuple(sorted(frameworks)),
            dependency_manifests=tuple(dict.fromkeys(manifests)),
            package_managers=tuple(sorted(pkg_managers)),
            test_frameworks=tuple(sorted(test_frameworks)),
            test_config_files=tuple(dict.fromkeys(test_configs)),
            layout_indicators=tuple(sorted(layouts)),
            risk_indicators=tuple(risks),
            evidence=tuple(dict.fromkeys(evidence)),
            external_dependencies=tuple(filtered_external),
            execution_strategy=strategy,
            has_tests=bool(test_files or test_frameworks),
        )


class JavaScriptTypeScriptCompatibilityAdapter:
    """Detection-only adapter for JavaScript and TypeScript repositories."""

    language_name = "JavaScript/TypeScript"

    def detect(self, workspace: _ScannedWorkspace) -> AdapterFindings | None:
        js_files = [rel for rel in workspace.files_by_rel if Path(rel).suffix.lower() in _JS_EXTS]
        ts_files = [rel for rel in workspace.files_by_rel if Path(rel).suffix.lower() in _TS_EXTS]
        has_pkg_json = "package.json" in workspace.files_by_rel
        if not js_files and not ts_files and not has_pkg_json:
            return None

        frameworks: set[str] = set()
        manifests: list[str] = []
        pkg_managers: set[str] = set()
        test_frameworks: set[str] = set()
        test_configs: list[str] = []
        layouts: set[str] = {"has_js_ts_files"}
        evidence: list[str] = []

        if ts_files:
            evidence.append(f"{len(ts_files)} TypeScript file(s)")
        if js_files:
            evidence.append(f"{len(js_files)} JavaScript file(s)")

        for lock_file, pm in (
            ("package-lock.json", "npm"),
            ("pnpm-lock.yaml", "pnpm"),
            ("yarn.lock", "yarn"),
            ("bun.lockb", "bun"),
        ):
            if lock_file in workspace.files_by_rel:
                manifests.append(lock_file)
                pkg_managers.add(pm)

        if has_pkg_json:
            manifests.insert(0, "package.json")
            pkg_managers.add("npm")
            raw = _safe_read_text(workspace.root, "package.json")
            if raw is not None:
                try:
                    pkg = json.loads(raw)
                except json.JSONDecodeError:
                    pkg = {}
                if isinstance(pkg, dict):
                    if "workspaces" in pkg:
                        layouts.add("monorepo_workspaces")
                    all_deps: dict[str, object] = {}
                    for key in ("dependencies", "devDependencies", "peerDependencies"):
                        section = pkg.get(key)
                        if isinstance(section, dict):
                            all_deps.update(section)
                    for dep_name, fw_label in _JS_FRAMEWORK_DEPS.items():
                        if dep_name in all_deps:
                            frameworks.add(fw_label)
                    for tf_dep, tf_label in (
                        ("vitest", "vitest"),
                        ("jest", "jest"),
                        ("mocha", "mocha"),
                        ("@playwright/test", "playwright"),
                    ):
                        if tf_dep in all_deps:
                            test_frameworks.add(tf_label)
                            evidence.append(f"{tf_dep} in package.json")

        for cfg in (
            "tsconfig.json",
            "vitest.config.ts",
            "vitest.config.js",
            "jest.config.ts",
            "jest.config.js",
            "jest.config.mjs",
        ):
            if cfg in workspace.files_by_rel:
                test_configs.append(cfg)
                if cfg.startswith("vitest."):
                    test_frameworks.add("vitest")
                elif cfg.startswith("jest."):
                    test_frameworks.add("jest")

        return AdapterFindings(
            language_name=self.language_name,
            frameworks=tuple(sorted(frameworks)),
            dependency_manifests=tuple(dict.fromkeys(manifests)),
            package_managers=tuple(sorted(pkg_managers)),
            test_frameworks=tuple(sorted(test_frameworks)),
            test_config_files=tuple(dict.fromkeys(test_configs)),
            layout_indicators=tuple(sorted(layouts)),
            evidence=tuple(dict.fromkeys(evidence)),
        )


def _extract_call_pair(func: ast.expr) -> tuple[str, str] | None:
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return (func.value.id, func.attr)
    return None


class RepositoryCompatibilityDetector:
    """Builds a RepositoryProfile and CompatibilityReport without executing repo code."""

    def __init__(self, adapters: tuple[LanguageCompatibilityAdapter, ...] | None = None) -> None:
        self._adapters: tuple[LanguageCompatibilityAdapter, ...] = adapters or (
            PythonCompatibilityAdapter(),
            JavaScriptTypeScriptCompatibilityAdapter(),
        )

    def analyze(
        self,
        workspace_path: Path,
        *,
        execution_image: str | None = None,
    ) -> tuple[RepositoryProfile, CompatibilityReport]:
        scanned = _scan_workspace(workspace_path)
        lang_counts: dict[str, tuple[int, int]] = {}
        for rel, size in scanned.files_by_rel.items():
            ext = Path(rel).suffix.lower()
            if ext in _PYTHON_EXTS:
                lang = "Python"
            elif ext in _TS_EXTS:
                lang = "TypeScript"
            elif ext in _JS_EXTS:
                lang = "JavaScript"
            else:
                continue
            prev_count, prev_bytes = lang_counts.get(lang, (0, 0))
            lang_counts[lang] = (prev_count + 1, prev_bytes + size)

        total_code_files = sum(count for count, _ in lang_counts.values())
        languages: list[LanguageDetection] = []
        distribution: dict[str, float] = {}
        for lang_name, (count, byte_count) in sorted(
            lang_counts.items(), key=lambda item: (-item[1][0], item[0])
        ):
            pct = round((count / total_code_files) * 100.0, 1) if total_code_files > 0 else 0.0
            languages.append(
                LanguageDetection(
                    name=lang_name,
                    file_count=count,
                    byte_count=byte_count,
                    percentage=pct,
                )
            )
            distribution[lang_name] = pct

        findings_by_lang: dict[str, AdapterFindings] = {}
        for adapter in self._adapters:
            found = adapter.detect(scanned)
            if found is not None:
                findings_by_lang[adapter.language_name] = found

        frameworks = sorted({fw for f in findings_by_lang.values() for fw in f.frameworks})
        manifests = list(dict.fromkeys(m for f in findings_by_lang.values() for m in f.dependency_manifests))
        pkg_managers = sorted({pm for f in findings_by_lang.values() for pm in f.package_managers})
        test_frameworks = sorted({tf for f in findings_by_lang.values() for tf in f.test_frameworks})
        test_configs = list(dict.fromkeys(c for f in findings_by_lang.values() for c in f.test_config_files))
        layouts = sorted({l for f in findings_by_lang.values() for l in f.layout_indicators})
        risks = [r for f in findings_by_lang.values() for r in f.risk_indicators]
        evidence = list(dict.fromkeys(e for f in findings_by_lang.values() for e in f.evidence))

        confidence: Literal["high", "medium", "low"] = (
            "high"
            if (manifests or test_frameworks or total_code_files >= 3)
            else ("medium" if total_code_files > 0 else "low")
        )

        profile = RepositoryProfile(
            languages=tuple(languages),
            language_distribution=distribution,
            frameworks=tuple(frameworks),
            dependency_manifests=tuple(manifests),
            package_managers=tuple(pkg_managers),
            test_frameworks=tuple(test_frameworks),
            test_config_files=tuple(test_configs),
            layout_indicators=tuple(layouts),
            risk_indicators=tuple(risks),
            confidence=confidence,
            evidence=tuple(evidence),
        )

        has_other_code_or_markers = any(
            Path(rel).name in {"go.mod", "Cargo.toml", "pom.xml", "build.gradle"}
            or Path(rel).suffix.lower() in {".go", ".rs", ".java", ".kt", ".rb", ".php", ".c", ".cpp"}
            for rel in scanned.files_by_rel
        )
        report = self._build_report(
            profile=profile,
            python_findings=findings_by_lang.get("Python"),
            js_ts_findings=findings_by_lang.get("JavaScript/TypeScript"),
            execution_image=execution_image or resolve_execution_docker_image(),
            has_other_code_or_markers=has_other_code_or_markers,
        )
        return profile, report

    @staticmethod
    def _build_report(
        *,
        profile: RepositoryProfile,
        python_findings: AdapterFindings | None,
        js_ts_findings: AdapterFindings | None,
        execution_image: str,
        has_other_code_or_markers: bool = False,
    ) -> CompatibilityReport:
        supported: list[str] = []
        unsupported: list[str] = []
        missing: list[str] = []
        diagnostics: list[str] = []
        blocking: list[str] = []
        hints: list[str] = []

        if python_findings is not None:
            supported.extend([
                "Python language detection",
                "Python AST code analysis & hybrid retrieval",
                "Python candidate patch generation & validation",
            ])
            lang_cap: LanguageCapabilityStatus = "supported"
            code_cap: CoreCapabilityStatus = "supported"
            patch_cap: CoreCapabilityStatus = "supported"
        elif js_ts_findings is not None:
            supported.append("JavaScript/TypeScript language & manifest detection")
            unsupported.extend([
                "JavaScript/TypeScript AST code analysis",
                "JavaScript/TypeScript patch generation",
                "JavaScript/TypeScript Docker test execution",
            ])
            lang_cap = "detection_only"
            code_cap = "unsupported"
            patch_cap = "unsupported"
            blocking.append("Repository contains JavaScript/TypeScript only; Phase 1 supports Python analysis and patching only.")
            hints.append("JavaScript/TypeScript execution is planned in Phase 4.")
        elif not has_other_code_or_markers:
            supported.extend([
                "Issue-driven Python patch generation (empty repository)",
                "Python candidate patch generation & validation",
            ])
            unsupported.append("Isolated M4 Docker test execution (until tests are added)")
            missing.append("Python source and test suite (to be created by issue-driven patch)")
            hints.append("Generate a patch that creates Python source and test files under tests/.")
            lang_cap = "detection_only"
            code_cap = "supported"
            patch_cap = "supported"
        else:
            unsupported.extend([
                "Language detection (no supported Python/JS/TS files found)",
                "Code analysis",
                "Patch generation",
                "Isolated Docker test execution",
            ])
            lang_cap = "unsupported"
            code_cap = "unsupported"
            patch_cap = "unsupported"
            blocking.append("No supported Python, JavaScript, or TypeScript source files were detected.")

        if python_findings is not None and js_ts_findings is not None:
            unsupported.append("JavaScript/TypeScript AST analysis and test execution")
            diagnostics.append("Mixed Python and JavaScript/TypeScript repository detected; Python workflows are active.")

        # Evaluate M4 test execution readiness for Python
        exec_cap: ExecutionCapabilityStatus = "unsupported"
        m4_ready = False
        strategy: str | None = python_findings.execution_strategy if python_findings else None

        if python_findings is not None:
            if python_findings.external_dependencies:
                exec_cap = "blocked"
                missing.append("Offline Python wheelhouse for declared dependencies")
                blocking.append(
                    "External Python dependencies declared ("
                    + ", ".join(python_findings.external_dependencies[:5])
                    + ") with no offline wheelhouse provisioned."
                )
                hints.append("Provision a trusted offline wheelhouse or test stdlib-only modules.")

            for risk in python_findings.risk_indicators:
                if risk.code == "top_level_network_call":
                    exec_cap = "blocked"
                    blocking.append(risk.message)
                    hints.append("Refactor top-level network downloads out of import paths.")

            if strategy == "pytest" and execution_image == DEFAULT_PINNED_PYTHON_IMAGE:
                exec_cap = "blocked"
                missing.append("Trusted pytest Docker image (EXECUTION_DOCKER_IMAGE)")
                blocking.append(
                    "Repository uses pytest, but EXECUTION_DOCKER_IMAGE is set to the base python:3.12-slim image."
                )
                hints.append(
                    "Set EXECUTION_DOCKER_IMAGE=repofixer-python-test@sha256:a8d36e3b60bb83810b23a7ac4a0256ad719edd42aef8b356bac948683333a500."
                )

            if not python_findings.has_tests:
                if exec_cap != "blocked":
                    exec_cap = "unsupported"
                missing.append("Python test suite (tests/ directory or test_*.py)")
                blocking.append("No Python test suite or test runner configuration was detected.")
                hints.append("Add a tests/ directory or unittest/pytest test files.")

            if not blocking and strategy is not None:
                exec_cap = "supported"
                m4_ready = True
                supported.append(f"Isolated M4 Docker execution ({strategy})")
            else:
                unsupported.append("Isolated M4 Docker test execution")
        elif js_ts_findings is not None:
            exec_cap = "unsupported"

        if python_findings is not None and m4_ready:
            overall: OverallCompatibilityStatus = "ready"
            diagnostics.append(f"Repository is ready for Python M3 generation and M4 {strategy} execution.")
        elif python_findings is not None:
            overall = "partially_supported"
            diagnostics.append(
                "Python code indexing and patch generation are supported, but M4 test execution is currently blocked or unsupported."
            )
        elif js_ts_findings is None and not has_other_code_or_markers:
            overall = "partially_supported"
            diagnostics.append(
                "Empty repository with no existing source files; issue-driven Python patch generation is supported."
            )
        else:
            overall = "unsupported"
            diagnostics.append("Repository is not yet supported for automated patch generation or M4 execution.")

        return CompatibilityReport(
            status=overall,
            language_detection=lang_cap,
            code_analysis=code_cap,
            patch_generation=patch_cap,
            test_execution=exec_cap,
            supported_capabilities=tuple(dict.fromkeys(supported)),
            unsupported_capabilities=tuple(dict.fromkeys(unsupported)),
            missing_requirements=tuple(dict.fromkeys(missing)),
            m4_ready=m4_ready,
            detected_execution_strategy=strategy,
            diagnostics=tuple(dict.fromkeys(diagnostics)),
            blocking_reasons=tuple(dict.fromkeys(blocking)),
            remediation_hints=tuple(dict.fromkeys(hints)),
        )


class RepositoryCompatibilityCache:
    """Internal-APFS JSON cache for repository compatibility results (zero SQLite schema changes)."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._dir = cache_dir or (INTERNAL_STATE_BASE / "compatibility")

    def _entry_path(self, repository_id: UUID) -> Path:
        return self._dir / f"{repository_id}.json"

    def get(self, repository_id: UUID, *, expected_commit_sha: str | None = None) -> RepositoryCompatibilityResult | None:
        path = self._entry_path(repository_id)
        if not path.exists() or path.is_symlink():
            return None
        try:
            loaded = RepositoryCompatibilityResult.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if expected_commit_sha is not None and loaded.commit_sha != expected_commit_sha:
            return None
        return loaded

    def save(self, result: RepositoryCompatibilityResult) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._dir, 0o700)
        except OSError:
            pass
        path = self._entry_path(result.repository_id)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._dir,
                prefix=f".{result.repository_id}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(result.model_dump_json())
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def delete(self, repository_id: UUID) -> None:
        path = self._entry_path(repository_id)
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass


def build_compatibility_result(
    *,
    repository_id: UUID,
    commit_sha: str | None,
    workspace_path: Path,
    detector: RepositoryCompatibilityDetector | None = None,
    execution_image: str | None = None,
) -> RepositoryCompatibilityResult:
    """Analyze workspace_path and return a sanitized RepositoryCompatibilityResult."""
    active_detector = detector or RepositoryCompatibilityDetector()
    profile, report = active_detector.analyze(workspace_path, execution_image=execution_image)
    return RepositoryCompatibilityResult(
        repository_id=repository_id,
        commit_sha=commit_sha,
        profile=profile,
        report=report,
        analyzed_at=datetime.now(timezone.utc),
    )
