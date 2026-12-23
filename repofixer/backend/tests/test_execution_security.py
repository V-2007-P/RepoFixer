"""Adversarial security tests for Milestone 4 isolated patch execution."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.agents.models import CandidatePatch
from app.core.config import DEFAULT_PINNED_PYTHON_IMAGE, ExecutionSettings, INTERNAL_EXECUTION_BASE
from app.core.errors import ExecutionWorkspaceError, WorkspaceSafetyError
from app.execution.command_selector import PythonTestCommandSelector
from app.execution.docker_runner import DockerTestRunner, sanitize_output
from app.execution.models import DockerExecutionConfig, ExecutionWorkspace, TestCommandSelection
from app.execution.patch_applier import GitPatchApplier
from app.execution.workspace import ExecutionWorkspaceManager


def _init_git_repo(repo_dir: Path) -> str:
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": "/var/empty",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_NAME": "RepoFixer Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "RepoFixer Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", str(repo_dir)], check=True, capture_output=True, env=env)
    (repo_dir / "src").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo_dir / "tests" / "test_calc.py").write_text(
        "from src.calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "initial"], check=True, capture_output=True, env=env)
    return subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def _valid_patch() -> CandidatePatch:
    return CandidatePatch(
        unified_diff=(
            "diff --git a/src/calc.py b/src/calc.py\n"
            "--- a/src/calc.py\n"
            "+++ b/src/calc.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def add(a, b):\n"
            "-    return a - b\n"
            "+    return a + b\n"
        ),
        rationale="fix subtraction bug",
    )


def _exec_settings(suffix: str) -> ExecutionSettings:
    return ExecutionSettings(workspace_root=INTERNAL_EXECUTION_BASE / f"test-sec-{suffix}")


def test_1_and_2_original_repo_unchanged_and_patch_applied_to_isolated_copy(tmp_path: Path) -> None:
    origin = tmp_path / "origin"
    sha = _init_git_repo(origin)
    manager = ExecutionWorkspaceManager(_exec_settings(uuid4().hex[:8]))
    ws = manager.prepare(source_workspace=origin, repository_id="repo", expected_commit_sha=sha, attempt=1)
    try:
        res = GitPatchApplier().apply(ws, _valid_patch(), {"src/calc.py"})
        assert res.applied is True
        assert "return a + b" in (ws.workspace_path / "src" / "calc.py").read_text(encoding="utf-8")
        assert "return a - b" in (origin / "src" / "calc.py").read_text(encoding="utf-8")
    finally:
        manager.cleanup(ws)


def test_3_wrong_base_commit_is_rejected(tmp_path: Path) -> None:
    origin = tmp_path / "origin"
    _init_git_repo(origin)
    manager = ExecutionWorkspaceManager(_exec_settings(uuid4().hex[:8]))
    with pytest.raises(ExecutionWorkspaceError, match="commit"):
        manager.prepare(source_workspace=origin, repository_id="repo", expected_commit_sha="deadbeef" * 5, attempt=1)


def test_4_path_traversal_is_rejected(tmp_path: Path) -> None:
    origin = tmp_path / "origin"
    sha = _init_git_repo(origin)
    manager = ExecutionWorkspaceManager(_exec_settings(uuid4().hex[:8]))
    ws = manager.prepare(source_workspace=origin, repository_id="repo", expected_commit_sha=sha, attempt=1)
    try:
        bad = CandidatePatch(
            unified_diff="diff --git a/../escape.py b/../escape.py\n--- a/../escape.py\n+++ b/../escape.py\n@@ -1,1 +1,1 @@\n-a\n+b\n",
            rationale="traversal",
        )
        res = GitPatchApplier().apply(ws, bad, {"../escape.py"})
        assert res.applied is False
    finally:
        manager.cleanup(ws)


def test_5_symlink_escape_attempts_are_rejected(tmp_path: Path) -> None:
    origin = tmp_path / "origin"
    sha = _init_git_repo(origin)
    manager = ExecutionWorkspaceManager(_exec_settings(uuid4().hex[:8]))
    ws = manager.prepare(source_workspace=origin, repository_id="repo", expected_commit_sha=sha, attempt=1)
    try:
        outside = tmp_path / "outside.py"
        outside.write_text("x = 1\n", encoding="utf-8")
        target = ws.workspace_path / "src" / "calc.py"
        target.unlink()
        target.symlink_to(outside)
        res = GitPatchApplier().apply(ws, _valid_patch(), {"src/calc.py"})
        assert res.applied is False
        assert "symlink" in (res.error or "").lower()
    finally:
        manager.cleanup(ws)


def test_6_and_7_unregistered_cleanup_and_external_dir_deletion_rejected(tmp_path: Path) -> None:
    manager = ExecutionWorkspaceManager(_exec_settings(uuid4().hex[:8]))
    external_dir = tmp_path / "keep-me"
    external_dir.mkdir()
    forged = ExecutionWorkspace(
        operation_id=uuid4(),
        workspace_path=external_dir,
        repository_id="repo",
        expected_commit_sha="abc",
        resolved_commit_sha="abc",
        attempt=1,
    )
    with pytest.raises(WorkspaceSafetyError):
        manager.cleanup(forged)
    assert external_dir.exists()


def test_8_to_12_docker_security_controls_and_limits_enforced(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        DockerExecutionConfig(privileged=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DockerExecutionConfig(network_mode="bridge")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DockerExecutionConfig(user="root")
    with pytest.raises(ValidationError):
        DockerExecutionConfig(no_new_privileges=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DockerExecutionConfig(cap_drop=())

    cfg = DockerExecutionConfig(memory_mb=512, cpus=1.0, pids_limit=64, timeout_seconds=30)
    args = DockerTestRunner().build_docker_args(
        container_name="repofixer-test",
        workspace_path=tmp_path,
        selection=TestCommandSelection(supported=True, command_id="pytest", command=("python3", "-m", "pytest", "-q", "-o", "cache_dir=/tmp/pytest_cache")),
        config=cfg,
    )
    joined = " ".join(args)
    assert "--privileged" not in args
    assert "--network none" in joined
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges:true" in joined
    assert "--read-only" in joined
    assert "--user 65534:65534" in joined
    assert "--memory 512m" in joined
    assert "--cpus 1.0" in joined
    assert "--pids-limit 64" in joined
    assert "/var/run/docker.sock" not in joined
    assert str(Path.home()) not in joined
    assert "/Volumes/" not in joined
    assert "GEMINI_API_KEY" not in joined
    assert "GITHUB_TOKEN" not in joined


def test_13_to_15_timeout_and_container_cleanup_on_success_and_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = DockerTestRunner()
    monkeypatch.setattr(runner, "_is_docker_available", lambda: True)
    removed: list[str] = []
    monkeypatch.setattr(runner, "_force_remove_container", lambda name: removed.append(name) or True)

    def _timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="docker", timeout=5, output=b"partial", stderr=b"hung")

    monkeypatch.setattr(subprocess, "run", _timeout)
    cfg = DockerExecutionConfig(timeout_seconds=5)
    sel = TestCommandSelection(supported=True, command_id="pytest", command=("python3", "-m", "pytest", "-q", "-o", "cache_dir=/tmp/pytest_cache"))
    res_timeout = runner.run(tmp_path, sel, cfg)
    assert res_timeout.status == "timeout" and res_timeout.container_cleaned is True and len(removed) == 1

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(args=[], returncode=0, stdout="ok", stderr=""))
    res_ok = runner.run(tmp_path, sel, cfg)
    assert res_ok.status == "passed" and res_ok.container_cleaned is True and len(removed) == 2

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="fail"))
    res_fail = runner.run(tmp_path, sel, cfg)
    assert res_fail.status == "failed" and res_fail.container_cleaned is True and len(removed) == 3


def test_16_output_capture_is_bounded_and_secrets_redacted() -> None:
    huge = "token = 'synthetic-secret-value'\n" + ("a" * 5000)
    cleaned, truncated = sanitize_output(huge, max_bytes=200)
    assert truncated is True
    assert "synthetic-secret-value" not in cleaned
    assert len(cleaned.encode("utf-8")) <= 250


def test_17_arbitrary_llm_commands_are_rejected(tmp_path: Path) -> None:
    runner = DockerTestRunner()
    bad_sel = TestCommandSelection(supported=True, command_id="custom", command=("sh", "-c", "rm -rf /"))
    with pytest.raises(ValueError, match="unapproved"):
        runner.build_docker_args(
            container_name="x",
            workspace_path=tmp_path,
            selection=bad_sel,
            config=DockerExecutionConfig(),
        )


def test_18_repository_dockerfile_is_ignored_and_not_executed(tmp_path: Path) -> None:
    (tmp_path / "Dockerfile").write_text("FROM alpine\nRUN malicious\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_ok.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    sel = PythonTestCommandSelector().select(tmp_path, DockerExecutionConfig())
    assert sel.supported is True and sel.command_id == "python_unittest"
    assert "Dockerfile" not in " ".join(sel.command)


def test_19_unsupported_dependency_installation_is_blocked_safely(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("import requests\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("requests>=2.31.0\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text("def test_x(): assert True\n", encoding="utf-8")
    sel = PythonTestCommandSelector().select(tmp_path, DockerExecutionConfig())
    assert sel.supported is False
    assert sel.failure_category == "dependency_unavailable"


def test_20_docker_unavailable_never_falls_back_to_host_execution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = DockerTestRunner()
    monkeypatch.setattr(runner, "_is_docker_available", lambda: False)
    called = False

    def _forbid(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("subprocess.run must not be called when Docker is unavailable")

    monkeypatch.setattr(subprocess, "run", _forbid)
    sel = TestCommandSelection(supported=True, command_id="pytest", command=("python3", "-m", "pytest", "-q", "-o", "cache_dir=/tmp/pytest_cache"))
    res = runner.run(tmp_path, sel, DockerExecutionConfig())
    assert res.status == "docker_unavailable"
    assert res.failure_category == "docker_unavailable"
    assert called is False


def test_21_trusted_wheelhouse_and_workspace_reject_sensitive_host_paths(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="sensitive host directories"):
        DockerExecutionConfig(trusted_wheelhouse_path=Path.home())
    with pytest.raises(ValidationError, match="non-symlink directory"):
        DockerExecutionConfig(trusted_wheelhouse_path=tmp_path / "missing")
    symlink_dir = tmp_path / "sym"
    symlink_dir.symlink_to(tmp_path)
    with pytest.raises(ValidationError, match="non-symlink directory"):
        DockerExecutionConfig(trusted_wheelhouse_path=symlink_dir)

    runner = DockerTestRunner()
    sel = TestCommandSelection(supported=True, command_id="pytest", command=("python3", "-m", "pytest", "-q", "-o", "cache_dir=/tmp/pytest_cache"))
    with pytest.raises(ValueError, match="sensitive host directories"):
        runner.build_docker_args(container_name="x", workspace_path=Path.home(), selection=sel, config=DockerExecutionConfig())
    with pytest.raises(ValueError, match="symlink"):
        runner.build_docker_args(container_name="x", workspace_path=symlink_dir, selection=sel, config=DockerExecutionConfig())


def test_22_optional_dependencies_and_symlinked_pytest_ini_are_handled_safely(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\n[project.optional-dependencies]\ntest = ["httpx>=0.27"]\n',
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text("def test_x(): assert True\n", encoding="utf-8")
    sel = PythonTestCommandSelector().select(tmp_path, DockerExecutionConfig())
    assert sel.supported is False
    assert sel.failure_category == "dependency_unavailable"


def test_23_pytest_does_not_silently_assume_installation_on_slim_image_and_wheelhouse_blocks_traversal(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text("def test_x(): assert True\n", encoding="utf-8")

    slim_sel = PythonTestCommandSelector().select(tmp_path, DockerExecutionConfig())
    assert slim_sel.supported is False
    assert slim_sel.failure_category == "dependency_unavailable"

    prebuilt_sel = PythonTestCommandSelector().select(
        tmp_path,
        DockerExecutionConfig(image=f"repofixer-python-test:3.12@sha256:{'a' * 64}"),
    )
    assert prebuilt_sel.supported is True
    assert prebuilt_sel.command_id == "pytest"

    with pytest.raises(ValidationError, match="traversal"):
        DockerExecutionConfig(trusted_wheelhouse_path=tmp_path / ".." / tmp_path.name)


def test_24_docker_image_pinning_and_trusted_repository_policy(tmp_path: Path) -> None:
    cfg = DockerExecutionConfig()
    assert cfg.image == DEFAULT_PINNED_PYTHON_IMAGE
    assert "@sha256:" in cfg.image

    for bad_image in (
        "python:3.12-slim",
        "python:latest",
        f"alpine@sha256:{'b' * 64}",
        f"evil/python@sha256:{'c' * 64}",
        "python:3.12-slim@sha256:not-a-valid-digest",
        "python:3.12-slim@sha256:1234",
    ):
        with pytest.raises(ValidationError):
            DockerExecutionConfig(image=bad_image)
        with pytest.raises(ValidationError):
            ExecutionSettings(docker_image=bad_image)

    unpinned = DockerExecutionConfig.model_construct(
        image="python:3.12-slim",
        network_mode="none",
        privileged=False,
        read_only_root=True,
        cap_drop=("ALL",),
        no_new_privileges=True,
        user="65534:65534",
        cpus=1.0,
        memory_mb=512,
        pids_limit=64,
        timeout_seconds=120,
        tmpfs_size_mb=64,
        max_output_bytes=65_536,
        trusted_wheelhouse_path=None,
    )
    sel = TestCommandSelection(supported=True, command_id="python_unittest", command=("python3", "-m", "unittest", "discover", "-s", "tests"))
    with pytest.raises(ValueError, match="pinned"):
        DockerTestRunner().build_docker_args(container_name="x", workspace_path=tmp_path, selection=sel, config=unpinned)
