"""Deterministic, allowlisted Python test-command discovery."""

from __future__ import annotations

import ast
import configparser
import re
import tomllib
from pathlib import Path, PurePosixPath
from typing import Protocol

from app.execution.models import DockerExecutionConfig, FrameworkDetectionResult, TestCommandSelection

ALLOWED_TEST_COMMANDS: dict[str, tuple[str, ...]] = {
    "pytest": ("python3", "-m", "pytest", "-q", "-o", "cache_dir=/tmp/pytest_cache"),
    "python_unittest": ("python3", "-m", "unittest", "discover", "-s", "tests"),
    "python_unittest_root": ("python3", "-m", "unittest", "discover"),
    "python_compile_smoke": ("python3", "-m", "compileall", "-q", "."),
}

_TARGETED_UNITTEST_PATH_RE = re.compile(r"^tests(?:/[A-Za-z0-9_.-]+)+\.py$")
_TARGETED_UNITTEST_MODULE_RE = re.compile(r"^tests(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")


def build_targeted_unittest_command(target: str) -> tuple[str, ...]:
    """Build a strictly validated, shell-free targeted `python3 -m unittest` command."""
    clean = target.strip()
    if (
        not clean
        or clean.startswith("-")
        or "\\" in clean
        or "\x00" in clean
        or any(ch.isspace() for ch in clean)
    ):
        raise ValueError("Invalid targeted unittest target")
    if _TARGETED_UNITTEST_PATH_RE.fullmatch(clean):
        pure = PurePosixPath(clean)
        if pure.is_absolute() or ".." in pure.parts or any(part.startswith(".") for part in pure.parts):
            raise ValueError("Targeted unittest path cannot traverse or reference hidden files")
        return ("python3", "-m", "unittest", pure.as_posix())
    if _TARGETED_UNITTEST_MODULE_RE.fullmatch(clean):
        return ("python3", "-m", "unittest", clean)
    raise ValueError("Targeted unittest target must be under tests/ (*.py or tests.* module)")


def is_allowed_test_command(command: tuple[str, ...]) -> bool:
    """Return True only for exact allowlisted commands or validated targeted unittest commands."""
    if command in ALLOWED_TEST_COMMANDS.values():
        return True
    if len(command) == 4 and command[:3] == ("python3", "-m", "unittest"):
        try:
            return build_targeted_unittest_command(command[3]) == command
        except ValueError:
            return False
    return False

_NON_PYTHON_MARKERS = ("package.json", "go.mod", "Cargo.toml", "pom.xml", "build.gradle")
_DEP_NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)")
_TOX_PYTEST_RE = re.compile(r"(?:^|[:\s/])(?:pytest|py\.test)(?:[=<>!~\[\]\s]|$)")


class CommandSelector(Protocol):
    """Boundary for selecting an allowlisted test command for an isolated workspace."""

    def select(self, workspace_path: Path, config: DockerExecutionConfig) -> TestCommandSelection:
        """Inspect repository metadata and return an allowlisted command or block reason."""


class PythonTestCommandSelector:
    """Inspects safe Python metadata files and returns only allowlisted commands."""

    def detect_framework(self, workspace_path: Path) -> FrameworkDetectionResult:
        """Statically detect the Python test framework without rejecting unprovisioned dependencies."""
        root = workspace_path.resolve()
        if not root.exists() or not root.is_dir():
            return FrameworkDetectionResult(
                supported=False,
                reason="isolated workspace directory is missing",
                failure_category="unsupported_repository",
            )

        has_python_files = any(
            not p.is_symlink() and ".git" not in p.parts
            for p in root.rglob("*.py")
        )
        if not has_python_files:
            return FrameworkDetectionResult(
                supported=False,
                reason="repository contains no Python source or test files",
                failure_category="unsupported_repository",
            )

        if any((root / marker).exists() for marker in _NON_PYTHON_MARKERS) and not self._has_python_test_layout(root):
            return FrameworkDetectionResult(
                supported=False,
                reason="non-Python repository without supported Python test metadata",
                failure_category="unsupported_repository",
            )

        if self._uses_pytest(root):
            return FrameworkDetectionResult(
                supported=True,
                framework="pytest",
                command_id="pytest",
                requires_pytest=True,
            )

        if self._has_unittest_tests(root):
            cmd_id = "python_unittest" if (root / "tests").is_dir() else "python_unittest_root"
            return FrameworkDetectionResult(
                supported=True,
                framework="unittest",
                command_id=cmd_id,
                requires_pytest=False,
            )

        return FrameworkDetectionResult(
            supported=False,
            reason="no supported Python test runner metadata or test directory found",
            failure_category="unsupported_repository",
        )

    def finalize_selection(
        self,
        framework: FrameworkDetectionResult,
        config: DockerExecutionConfig,
        *,
        provisioned_env_path: Path | None = None,
        has_external_dependencies: bool = False,
    ) -> TestCommandSelection:
        """Validate final command eligibility after dependency parsing and provisioning."""
        if not framework.supported or framework.command_id is None:
            return TestCommandSelection(
                supported=False,
                reason=framework.reason or "no supported Python test runner metadata or test directory found",
                failure_category=framework.failure_category if framework.failure_category != "none" else "unsupported_repository",
            )

        effective_env = provisioned_env_path or config.provisioned_env_path
        if has_external_dependencies and effective_env is None and config.trusted_wheelhouse_path is None:
            return TestCommandSelection(
                supported=False,
                reason=(
                    "repository declares external dependencies that cannot be installed "
                    "with network disabled and no trusted wheelhouse configured"
                ),
                failure_category="dependency_unavailable",
            )

        if framework.requires_pytest:
            if (
                self._is_base_stdlib_image(config.image)
                and effective_env is None
                and config.trusted_wheelhouse_path is None
            ):
                return TestCommandSelection(
                    supported=False,
                    reason=(
                        "repository requires pytest, which is not preinstalled in the base "
                        f"'{config.image}' image when network is disabled and no trusted wheelhouse is configured"
                    ),
                    failure_category="dependency_unavailable",
                )
            return TestCommandSelection(
                supported=True,
                command_id="pytest",
                command=ALLOWED_TEST_COMMANDS["pytest"],
            )

        return TestCommandSelection(
            supported=True,
            command_id=framework.command_id,
            command=ALLOWED_TEST_COMMANDS[framework.command_id],
        )

    def select(self, workspace_path: Path, config: DockerExecutionConfig) -> TestCommandSelection:
        """Backward-compatible single-call wrapper combining detection and eligibility validation."""
        framework = self.detect_framework(workspace_path)
        if not framework.supported:
            return self.finalize_selection(framework, config)

        declared_deps = self._collect_declared_dependencies(workspace_path.resolve())
        external_deps = [dep for dep in declared_deps if dep.lower() not in {"pytest", "pip", "setuptools", "wheel"}]
        return self.finalize_selection(
            framework,
            config,
            provisioned_env_path=config.provisioned_env_path,
            has_external_dependencies=bool(external_deps),
        )

    @staticmethod
    def _safe_read_text(root: Path, filename: str) -> str | None:
        candidate = root / filename
        if not candidate.exists() or candidate.is_symlink() or not candidate.is_file():
            return None
        try:
            candidate.resolve().relative_to(root)
        except ValueError:
            return None
        return candidate.read_text(encoding="utf-8", errors="replace")

    def _collect_declared_dependencies(self, root: Path) -> list[str]:
        deps: list[str] = []

        req_text = self._safe_read_text(root, "requirements.txt")
        if req_text is not None:
            for line in req_text.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or stripped.startswith("-"):
                    continue
                match = _DEP_NAME_RE.match(stripped)
                if match:
                    deps.append(match.group(1))

        pyproject_text = self._safe_read_text(root, "pyproject.toml")
        if pyproject_text is not None:
            try:
                data = tomllib.loads(pyproject_text)
            except tomllib.TOMLDecodeError:
                data = {}
            project = data.get("project")
            if isinstance(project, dict):
                raw_deps = project.get("dependencies", [])
                if isinstance(raw_deps, list):
                    for item in raw_deps:
                        if isinstance(item, str):
                            match = _DEP_NAME_RE.match(item)
                            if match:
                                deps.append(match.group(1))
                opt_deps = project.get("optional-dependencies")
                if isinstance(opt_deps, dict):
                    for group_items in opt_deps.values():
                        if isinstance(group_items, list):
                            for item in group_items:
                                if isinstance(item, str):
                                    match = _DEP_NAME_RE.match(item)
                                    if match:
                                        deps.append(match.group(1))

        setup_cfg = self._safe_read_text(root, "setup.cfg")
        if setup_cfg is not None:
            parser = configparser.ConfigParser()
            try:
                parser.read_string(setup_cfg)
                install_requires = parser.get("options", "install_requires", fallback="")
                for line in install_requires.splitlines():
                    match = _DEP_NAME_RE.match(line.strip())
                    if match:
                        deps.append(match.group(1))
            except configparser.Error:
                pass

        return deps

    def _uses_pytest(self, root: Path) -> bool:
        if (root / "pytest.ini").is_file() and not (root / "pytest.ini").is_symlink():
            return True
        pyproject_text = self._safe_read_text(root, "pyproject.toml")
        if pyproject_text is not None:
            try:
                data = tomllib.loads(pyproject_text)
                if isinstance(data.get("tool"), dict) and "pytest" in data["tool"]:
                    return True
            except tomllib.TOMLDecodeError:
                pass
        tox_text = self._safe_read_text(root, "tox.ini")
        if tox_text is not None:
            if "[pytest]" in tox_text:
                return True
            if self._tox_uses_pytest(tox_text):
                return True
        setup_cfg = self._safe_read_text(root, "setup.cfg")
        if setup_cfg is not None and "[tool:pytest]" in setup_cfg:
            return True
        if self._test_files_import_pytest(root):
            return True
        return False

    @staticmethod
    def _tox_uses_pytest(tox_text: str) -> bool:
        parser = configparser.ConfigParser(interpolation=None)
        try:
            parser.read_string(tox_text)
        except configparser.Error:
            return False
        if parser.has_section("pytest"):
            return True
        for section in parser.sections():
            if section != "testenv" and not section.startswith("testenv:"):
                continue
            for option in ("deps", "commands"):
                raw_value = parser.get(section, option, fallback="")
                for line in raw_value.splitlines():
                    stripped = line.split("#", 1)[0].strip()
                    if stripped and _TOX_PYTEST_RE.search(stripped):
                        return True
        return False

    @staticmethod
    def _test_files_import_pytest(root: Path) -> bool:
        search_root = root / "tests" if (root / "tests").is_dir() and not (root / "tests").is_symlink() else root
        for candidate in search_root.rglob("*.py"):
            if candidate.is_symlink() or ".git" in candidate.parts:
                continue
            name = candidate.name
            if not (name.startswith("test_") or name.endswith("_test.py")):
                continue
            try:
                resolved = candidate.resolve()
                resolved.relative_to(root)
                if resolved.stat().st_size > 256_000:
                    continue
                tree = ast.parse(resolved.read_text(encoding="utf-8", errors="replace"), filename=name)
            except (OSError, ValueError, SyntaxError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    if any(alias.name == "pytest" or alias.name.startswith("pytest.") for alias in node.names):
                        return True
                elif isinstance(node, ast.ImportFrom):
                    if node.module == "pytest" or (node.module or "").startswith("pytest."):
                        return True
        return False

    @staticmethod
    def _is_base_stdlib_image(image: str) -> bool:
        base = image.split("@", 1)[0].rsplit("/", 1)[-1]
        return base.startswith("python:") and base.endswith("-slim")

    @staticmethod
    def _has_unittest_tests(root: Path) -> bool:
        tests_dir = root / "tests"
        if tests_dir.is_dir() and not tests_dir.is_symlink():
            return any(not p.is_symlink() for p in tests_dir.rglob("test_*.py"))
        return any(
            not p.is_symlink() and ".git" not in p.parts
            for p in root.rglob("test_*.py")
        )

    def _has_python_test_layout(self, root: Path) -> bool:
        pytest_ini = root / "pytest.ini"
        return self._has_unittest_tests(root) or (pytest_ini.is_file() and not pytest_ini.is_symlink())
