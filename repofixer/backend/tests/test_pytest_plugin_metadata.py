"""Focused unit and Docker tests for safe repository pytest11 plugin discovery."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
import shutil
import subprocess
import uuid

import pytest

from app.core.config import (
    DependencyProvisioningSettings,
    INTERNAL_ENV_CACHE_BASE,
    INTERNAL_EXECUTION_BASE,
)
from app.execution.command_selector import ALLOWED_TEST_COMMANDS
from app.execution.docker_runner import DockerTestRunner
from app.execution.models import DockerExecutionConfig, TestCommandSelection
from app.execution.pytest_plugin_metadata import (
    extract_pytest_plugin_metadata,
    materialize_pytest_plugin_dist_info,
)
from app.execution.wheel_downloader import IsolatedWheelDownloader
from app.execution.wheel_verifier import VerifiedOfflineProvisioner
from app.execution.dependencies import DependencySpec, ParsedDependencyManifest


def test_1_extract_pyproject_pytest11_and_materialize_dist_info(tmp_path: Path) -> None:
    repo = tmp_path / "pytest-repeat"
    repo.mkdir()
    (repo / "pytest_repeat.py").write_text("# plugin module\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "pytest-repeat"\ndynamic = ["version"]\n\n'
        '[project.entry-points.pytest11]\nrepeat = "pytest_repeat"\n',
        encoding="utf-8",
    )

    meta = extract_pytest_plugin_metadata(repo)
    assert meta is not None
    assert meta.package_name == "pytest-repeat"
    assert meta.version == "0.0.0"
    assert meta.needs_src_pythonpath is False
    assert len(meta.entry_points) == 1
    assert meta.entry_points[0].name == "repeat"
    assert meta.entry_points[0].value == "pytest_repeat"

    meta_out = tmp_path / "meta-out"
    dist_info = materialize_pytest_plugin_dist_info(meta, meta_out)
    assert dist_info.is_dir()
    assert (dist_info / "METADATA").is_file()
    assert (dist_info / "entry_points.txt").is_file()

    # importlib.metadata discovers the entry point directly from meta_out.
    dists = list(importlib.metadata.distributions(path=[str(meta_out)]))
    assert len(dists) == 1
    eps = dists[0].entry_points.select(group="pytest11")
    assert [(e.name, e.value) for e in eps] == [("repeat", "pytest_repeat")]


def test_2_extract_setup_cfg_and_src_layout(tmp_path: Path) -> None:
    repo = tmp_path / "src-plugin"
    (repo / "src" / "my_plugin").mkdir(parents=True)
    (repo / "src" / "my_plugin" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "setup.cfg").write_text(
        "[metadata]\nname = my-plugin\nversion = 1.2.3\n\n"
        "[options.entry_points]\npytest11 =\n    myplugin = my_plugin:plugin\n",
        encoding="utf-8",
    )

    meta = extract_pytest_plugin_metadata(repo)
    assert meta is not None
    assert meta.package_name == "my-plugin"
    assert meta.version == "1.2.3"
    assert meta.needs_src_pythonpath is True
    assert meta.entry_points[0].name == "myplugin"
    assert meta.entry_points[0].value == "my_plugin:plugin"


def test_3_repo_without_pytest_plugin_returns_none(tmp_path: Path) -> None:
    repo = tmp_path / "plain-repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "plain-app"\nversion = "0.1.0"\ndependencies = ["pytest"]\n',
        encoding="utf-8",
    )
    assert extract_pytest_plugin_metadata(repo) is None


def test_4_malicious_setup_py_and_unsafe_entry_points_never_executed_or_accepted(tmp_path: Path) -> None:
    repo = tmp_path / "evil-repo"
    repo.mkdir()
    marker = tmp_path / "pwned.txt"
    (repo / "setup.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('pwned')\n",
        encoding="utf-8",
    )
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "evil"\n\n'
        '[build-system]\nrequires = ["evil-backend"]\nbuild-backend = "evil:build"\n\n'
        '[project.entry-points.pytest11]\n'
        'bad1 = "os:system(\'id\')"\n'
        'bad2 = "../escape"\n',
        encoding="utf-8",
    )

    meta = extract_pytest_plugin_metadata(repo)
    assert meta is None
    assert not marker.exists()


def test_5_docker_test_runner_mounts_repo_meta_readonly_with_network_none(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    deps = tmp_path / "deps"
    meta = tmp_path / "meta"
    ws.mkdir()
    deps.mkdir()
    meta.mkdir()

    args = DockerTestRunner().build_docker_args(
        container_name="m4-plugin-test",
        workspace_path=ws,
        selection=TestCommandSelection(
            supported=True,
            command_id="pytest",
            command=ALLOWED_TEST_COMMANDS["pytest"],
        ),
        config=DockerExecutionConfig(
            provisioned_env_path=deps,
            repo_metadata_path=meta,
            include_src_pythonpath=True,
        ),
    )
    joined = " ".join(args)
    assert "--network none" in joined
    assert "--read-only" in joined
    assert "--cap-drop ALL" in joined
    assert "--user 65534:65534" in joined
    assert f"{deps.resolve()}:/opt/repofixer-deps:ro" in joined
    assert f"{meta.resolve()}:/opt/repofixer-repo-meta:ro" in joined
    assert "PYTHONPATH=/opt/repofixer-deps:/opt/repofixer-repo-meta:/workspace/src" in args


@pytest.mark.docker
def test_6_real_docker_reproduces_and_fixes_pytest_plugin_discovery() -> None:
    docker_check = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=15)
    if docker_check.returncode != 0:
        pytest.skip("Docker daemon is not available")

    # Reuse existing cached pytest env if present; otherwise skip to avoid unnecessary network calls.
    cached_pytest = Path("/private/tmp/repofixer-env-cache/1c002b0f2e8ee13f28ddfab10e355503/site-packages")
    temp_cache: Path | None = None
    if not cached_pytest.is_dir():
        pytest.skip("Cached pytest environment not present; run M4 E2E or wheel downloader first")

    test_root = INTERNAL_EXECUTION_BASE / f"plugin-e2e-{uuid.uuid4().hex[:8]}"
    ws = test_root / "ws"
    meta_dir = test_root / "meta"
    ws.mkdir(parents=True, exist_ok=True)
    try:
        (ws / "pyproject.toml").write_text(
            '[project]\nname = "pytest-repeat"\ndynamic = ["version"]\n'
            '[project.entry-points.pytest11]\nrepeat = "pytest_repeat"\n',
            encoding="utf-8",
        )
        (ws / "pytest_repeat.py").write_text(
            "import pytest\n\n"
            "def pytest_addoption(parser):\n"
            "    parser.addoption('--count', action='store', default=1, type=int)\n\n"
            "def pytest_configure(config):\n"
            "    config.addinivalue_line('markers', 'repeat(n): repeat test n times')\n",
            encoding="utf-8",
        )
        (ws / "test_sample.py").write_text(
            "import pytest\n\n"
            "@pytest.mark.repeat(2)\n"
            "def test_repeat_marker_and_count(request):\n"
            "    assert request.config.getoption('--count') >= 1\n"
            "    markers = [m.name for m in request.node.iter_markers('repeat')]\n"
            "    assert 'repeat' in markers\n",
            encoding="utf-8",
        )

        runner = DockerTestRunner()
        selection = TestCommandSelection(
            supported=True,
            command_id="pytest",
            command=ALLOWED_TEST_COMMANDS["pytest"],
        )

        # 1. Reproduce failure without repo_metadata_path (strict mode -W error or --count).
        cmd_strict = TestCommandSelection(
            supported=True,
            command_id="pytest",
            command=ALLOWED_TEST_COMMANDS["pytest"],
        )
        # Check --count=2 fails without plugin metadata (use python3 -m pytest --help check via test_sample).
        (ws / "test_cli_count.py").write_text(
            "import subprocess, sys\n\n"
            "def test_count_flag_registered():\n"
            "    res = subprocess.run([sys.executable, '-m', 'pytest', '--count=2', '--version'], capture_output=True, text=True)\n"
            "    assert res.returncode == 0, res.stderr\n",
            encoding="utf-8",
        )
        fail_res = runner.run(
            ws,
            cmd_strict,
            DockerExecutionConfig(provisioned_env_path=cached_pytest),
        )
        assert fail_res.status == "failed"

        # 2. Extract static plugin metadata and run with repo_metadata_path mounted :ro.
        plugin_meta = extract_pytest_plugin_metadata(ws)
        assert plugin_meta is not None
        materialize_pytest_plugin_dist_info(plugin_meta, meta_dir)

        pass_res = runner.run(
            ws,
            selection,
            DockerExecutionConfig(
                provisioned_env_path=cached_pytest,
                repo_metadata_path=meta_dir,
                include_src_pythonpath=plugin_meta.needs_src_pythonpath,
            ),
        )
        assert pass_res.status == "passed", f"Expected pass, got: {pass_res.stdout}\n{pass_res.stderr}"
    finally:
        shutil.rmtree(test_root, ignore_errors=True)
        if temp_cache is not None:
            shutil.rmtree(temp_cache, ignore_errors=True)
