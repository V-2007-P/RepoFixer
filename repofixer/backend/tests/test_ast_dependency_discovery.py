"""Tests for non-executing Python AST dependency discovery, manifest precedence, and HITL gating."""

from __future__ import annotations

import hashlib
import subprocess
import zipfile
from pathlib import Path
from uuid import uuid4

from app.agents.models import CandidatePatch, FixPlan, IssueAnalysis, PlannedChange
from app.api.action_approvals import ActionApprovalService
from app.core.config import DependencyProvisioningSettings, ExecutionSettings
from app.execution.ast_dependencies import discover_ast_imports
from app.execution.dependencies import PythonDependencyManifestParser
from app.execution.docker_runner import DockerExecutionConfig, TestExecutionResult
from app.execution.hybrid_provisioner import HybridDependencyProvisioner
from app.execution.wheel_downloader import WheelDownloadResult
from app.execution.provisioner import ProvisioningResult, PythonEnvironmentProvisioner
from app.execution.wheel_verifier import IndependentWheelVerifier, WheelVerificationPolicy
from app.execution.workflow import PatchExecutionWorkflow
from app.models.action_approval import SqliteActionApprovalStore


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


# 1-9: AST discovery & conservative distribution mapping


def test_1_flask_import_maps_to_flask_distribution(tmp_path: Path) -> None:
    _write_files(tmp_path, {"server.py": "from flask import Flask, request, jsonify\n"})
    res = discover_ast_imports(tmp_path)
    flask_imports = [r for r in res.imports if r.module_name == "flask"]
    assert len(flask_imports) == 1
    assert flask_imports[0].classification == "third_party_mapped"
    assert flask_imports[0].distribution_name == "Flask"
    assert flask_imports[0].location == "production"
    assert flask_imports[0].source_file == "server.py"
    assert flask_imports[0].line == 1


def test_2_numpy_import_maps_to_numpy(tmp_path: Path) -> None:
    _write_files(tmp_path, {"util.py": "import numpy as np\n"})
    res = discover_ast_imports(tmp_path)
    np_imports = [r for r in res.imports if r.module_name == "numpy"]
    assert len(np_imports) == 1
    assert np_imports[0].classification == "third_party_mapped"
    assert np_imports[0].distribution_name == "numpy"


def test_3_stdlib_imports_excluded(tmp_path: Path) -> None:
    _write_files(tmp_path, {"util.py": "import json\nimport pickle\nfrom pathlib import Path\n"})
    parsed = PythonDependencyManifestParser().parse(tmp_path)
    assert parsed.has_external_dependencies is False
    assert parsed.runtime_deps == ()
    assert parsed.ast_discovery is not None
    assert all(r.classification == "stdlib" for r in parsed.ast_discovery.imports)


def test_4_local_imports_excluded(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "server.py": "import util\n",
            "util.py": "def get_estimated_price():\n    return 1\n",
            "tests/helpers.py": "def make_client():\n    return None\n",
            "tests/test_server.py": "import helpers\n",
        },
    )
    parsed = PythonDependencyManifestParser().parse(tmp_path)
    assert parsed.has_external_dependencies is False
    assert parsed.ast_discovery is not None
    local_mods = [r for r in parsed.ast_discovery.imports if r.classification == "local"]
    assert {r.module_name for r in local_mods} == {"util", "helpers"}


def test_5_relative_imports_excluded(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/a.py": "from . import b\nfrom ..other import c\n",
            "pkg/b.py": "x = 1\n",
        },
    )
    res = discover_ast_imports(tmp_path)
    assert len(res.imports) == 2
    assert all(r.classification == "relative" for r in res.imports)


def test_6_aliases_handled(tmp_path: Path) -> None:
    _write_files(tmp_path, {"app.py": "import numpy as np\nimport flask as fl\n"})
    res = discover_ast_imports(tmp_path)
    by_mod = {r.module_name: r for r in res.imports}
    assert by_mod["numpy"].distribution_name == "numpy"
    assert by_mod["numpy"].alias == "np"
    assert by_mod["flask"].distribution_name == "Flask"
    assert by_mod["flask"].alias == "fl"


def test_7_optional_imports_classified_correctly(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "app.py": (
                "try:\n"
                "    import yaml\n"
                "except ImportError:\n"
                "    yaml = None\n"
            )
        },
    )
    parsed = PythonDependencyManifestParser().parse(tmp_path)
    assert parsed.has_external_dependencies is False
    assert parsed.ast_discovery is not None
    assert len(parsed.ast_discovery.optional_imports) == 1
    assert parsed.ast_discovery.optional_imports[0].classification == "third_party_optional"
    assert parsed.ast_discovery.optional_imports[0].distribution_name == "PyYAML"


def test_8_type_checking_imports_handled(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "app.py": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n"
                "    import pandas\n"
            )
        },
    )
    parsed = PythonDependencyManifestParser().parse(tmp_path)
    assert parsed.has_external_dependencies is False
    assert parsed.ast_discovery is not None
    assert len(parsed.ast_discovery.type_checking_imports) == 1
    assert parsed.ast_discovery.type_checking_imports[0].classification == "type_checking"
    assert parsed.ast_discovery.type_checking_imports[0].distribution_name == "pandas"


def test_9_unknown_imports_not_guessed(tmp_path: Path) -> None:
    _write_files(tmp_path, {"app.py": "import obscure_proprietary_sdk\n"})
    parsed = PythonDependencyManifestParser().parse(tmp_path)
    assert parsed.has_external_dependencies is False
    assert len(parsed.unresolved_imports) == 1
    assert parsed.unresolved_imports[0].module_name == "obscure_proprietary_sdk"
    assert parsed.unresolved_imports[0].distribution_name is None
    assert any(w.code == "unresolved_ast_import" for w in parsed.warnings)


# 10-11: Manifest precedence & deduplication


def test_10_manifest_pins_take_precedence_over_inferred_imports(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "requirements.txt": "Flask==3.0.3\n",
            "server.py": "from flask import Flask\nimport numpy as np\n",
        },
    )
    parsed = PythonDependencyManifestParser().parse(tmp_path)
    assert parsed.inferred_dependencies_used is False
    assert [d.normalized_name for d in parsed.runtime_deps] == ["flask"]
    assert parsed.runtime_deps[0].specifier == "==3.0.3"
    assert parsed.runtime_deps[0].provenance == "manifest"
    assert len(parsed.undeclared_imports) == 1
    assert parsed.undeclared_imports[0].distribution_name == "numpy"
    assert any(w.code == "undeclared_ast_import" for w in parsed.warnings)


def test_11_duplicate_imports_do_not_create_duplicate_packages(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "server.py": "from flask import Flask\n",
            "routes.py": "from flask import jsonify\n",
            "tests/test_server.py": "import flask\n",
        },
    )
    parsed = PythonDependencyManifestParser().parse(tmp_path)
    assert parsed.inferred_dependencies_used is True
    assert len(parsed.runtime_deps) == 1
    assert parsed.runtime_deps[0].name == "Flask"
    assert parsed.runtime_deps[0].provenance == "ast_inference"
    assert parsed.runtime_deps[0].import_evidence == (
        "routes.py:1",
        "server.py:1",
        "tests/test_server.py:1",
    )


# 12-16: HITL gating, snapshot binding, differential consistency, and no setup.py exec


def _make_hitl_hybrid(tmp_path: Path):
    db_path = tmp_path / "hitl.db"
    hitl = ActionApprovalService(SqliteActionApprovalStore(db_path))
    cache_root = tmp_path / "cache"
    settings = DependencyProvisioningSettings(
        cache_root=cache_root,
        allow_network_provisioning=True,
    )
    dl_calls = {"count": 0}

    class _FakeDownloader:
        def download(self, parsed, *, extra_requirements=()):
            dl_calls["count"] += 1
            whl_dir = tmp_path / "dl"
            whl_dir.mkdir(parents=True, exist_ok=True)
            wheel_paths = []
            for spec in (*parsed.runtime_deps, *parsed.test_deps):
                whl = whl_dir / f"{spec.normalized_name}-1.0.0-py3-none-any.whl"
                dist_info = f"{spec.normalized_name}-1.0.0.dist-info"
                with zipfile.ZipFile(whl, "w") as zf:
                    zf.writestr(f"{spec.normalized_name}/__init__.py", "__version__ = '1.0.0'\n")
                    zf.writestr(f"{dist_info}/METADATA", f"Metadata-Version: 2.1\nName: {spec.name}\nVersion: 1.0.0\n")
                    zf.writestr(f"{dist_info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
                    zf.writestr(f"{dist_info}/RECORD", "")
                wheel_paths.append(whl)
            return WheelDownloadResult(
                status="downloaded",
                staging_dir=whl_dir,
                wheel_paths=tuple(wheel_paths),
                requirements_used=parsed.resolved_requirements,
            )

    class _FakeVerifiedProvisioner:
        def _get_builder_profile(self):
            from app.execution.provisioner import BuilderEnvironmentProfile

            return BuilderEnvironmentProfile(
                python_abi="cp312",
                cpu_arch="x86_64",
                sys_platform="linux",
                os_name="posix",
                pip_version="24.0",
            )

        def acquire_lease(self, key: str) -> None:
            return None

        def release_lease(self, key: str) -> None:
            return None

        def active_lease_count(self, key: str) -> int:
            return 0

        def provision_verified_wheels(self, *args, **kwargs):
            cache_key = str(kwargs.get("cache_key") or "verified-env")
            env_dir = cache_root / "envs" / cache_key / "site-packages"
            env_dir.mkdir(parents=True, exist_ok=True)
            return ProvisioningResult(
                status="provisioned",
                cache_key=cache_key,
                site_packages_path=env_dir,
                requirements_used=(),
            )

    offline = PythonEnvironmentProvisioner(
        settings=settings.model_copy(update={"allow_network_provisioning": False}),
    )
    hybrid = HybridDependencyProvisioner(
        settings=settings,
        offline_provisioner=offline,
        wheel_downloader=_FakeDownloader(),  # type: ignore[arg-type]
        verified_provisioner=_FakeVerifiedProvisioner(),  # type: ignore[arg-type]
        verifier=IndependentWheelVerifier(WheelVerificationPolicy()),
        action_approval_service=hitl,
    )
    return hybrid, hitl, dl_calls


def test_12_dependency_approval_required_before_download(tmp_path: Path) -> None:
    _write_files(tmp_path / "repo", {"server.py": "from flask import Flask\n", "util.py": "import numpy as np\n"})
    parsed = PythonDependencyManifestParser().parse(tmp_path / "repo")
    assert parsed.has_external_dependencies is True
    hybrid, hitl, dl_calls = _make_hitl_hybrid(tmp_path)

    res = hybrid.provision(
        parsed,
        repository_id=str(uuid4()),
        commit_sha="a" * 40,
        execution_context_id="ctx-ast-1",
        pin_lease=False,
    )
    assert res.provisioning_result.status == "dependency_unavailable"
    assert "HITL approval required" in res.provisioning_result.message
    assert dl_calls["count"] == 0
    pending = hitl.list_requests(execution_context_id="ctx-ast-1", status_filter="pending")
    assert len(pending) == 1


def test_13_rejection_blocks_provisioning(tmp_path: Path) -> None:
    _write_files(tmp_path / "repo", {"server.py": "from flask import Flask\n"})
    parsed = PythonDependencyManifestParser().parse(tmp_path / "repo")
    hybrid, hitl, dl_calls = _make_hitl_hybrid(tmp_path)
    repo_id = str(uuid4())

    hybrid.provision(parsed, repository_id=repo_id, commit_sha="b" * 40, execution_context_id="ctx-rej", pin_lease=False)
    req = hitl.list_requests(execution_context_id="ctx-rej", status_filter="pending")[0]
    hitl.decide(req.action_approval_id, decision="rejected", actor="reviewer", reason="blocked")

    res = hybrid.provision(
        parsed,
        repository_id=repo_id,
        commit_sha="b" * 40,
        execution_context_id="ctx-rej",
        network_approval_id=req.action_approval_id,
        pin_lease=False,
    )
    assert res.provisioning_result.status == "dependency_unavailable"
    assert dl_calls["count"] == 0


def test_14_approval_bound_to_exact_dependency_snapshot(tmp_path: Path) -> None:
    _write_files(tmp_path / "repo1", {"server.py": "from flask import Flask\n"})
    _write_files(tmp_path / "repo2", {"server.py": "from flask import Flask\nimport numpy as np\n"})
    parsed1 = PythonDependencyManifestParser().parse(tmp_path / "repo1")
    parsed2 = PythonDependencyManifestParser().parse(tmp_path / "repo2")

    hybrid, hitl, dl_calls = _make_hitl_hybrid(tmp_path)
    repo_id = str(uuid4())
    commit = "c" * 40

    # Approve external_network, then create & approve dependency_download for parsed1 (Flask only)
    hybrid.provision(parsed1, repository_id=repo_id, commit_sha=commit, execution_context_id="ctx-bind", pin_lease=False)
    net_req = hitl.list_requests(execution_context_id="ctx-bind", status_filter="pending")[0]
    hitl.decide(net_req.action_approval_id, decision="approved", actor="reviewer", reason="ok")

    hybrid.provision(parsed1, repository_id=repo_id, commit_sha=commit, execution_context_id="ctx-bind", pin_lease=False)
    dl_req = hitl.list_requests(execution_context_id="ctx-bind", status_filter="pending")[0]
    assert [d.normalized_name for d in dl_req.dependencies] == ["flask"]
    assert "server.py:1" in dl_req.dependencies[0].purpose
    hitl.decide(dl_req.action_approval_id, decision="approved", actor="reviewer", reason="ok")

    # Attempting to reuse parsed1's download_approval_id for parsed2 (Flask + numpy) must fail binding check!
    res = hybrid.provision(
        parsed2,
        repository_id=repo_id,
        commit_sha=commit,
        execution_context_id="ctx-bind",
        network_approval_id=net_req.action_approval_id,
        download_approval_id=dl_req.action_approval_id,
        pin_lease=False,
    )
    assert res.provisioning_result.status == "dependency_unavailable"
    assert dl_calls["count"] == 0


def test_15_base_and_patched_workspaces_use_same_dependency_hashes(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo_dir, check=True)
    (repo_dir / "server.py").write_text("from flask import Flask\ndef check():\n    return False\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)
    commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()

    hybrid, hitl, _ = _make_hitl_hybrid(tmp_path)
    parsed = PythonDependencyManifestParser().parse(repo_dir)
    repo_id = str(uuid4())
    for _ in range(3):
        hybrid.provision(parsed, repository_id=repo_id, commit_sha=commit_sha, execution_context_id="ctx-diff", pin_lease=False)
        for p in hitl.list_requests(execution_context_id="ctx-diff", status_filter="pending"):
            hitl.decide(p.action_approval_id, decision="approved", actor="reviewer", reason="ok")

    seen_env_paths: list[Path | None] = []

    class _DiffFakeRunner:
        def run(self, workspace_path: Path, selection, config: DockerExecutionConfig) -> TestExecutionResult:
            seen_env_paths.append(config.provisioned_env_path)
            content = (workspace_path / "server.py").read_text(encoding="utf-8")
            if "return True" in content:
                return TestExecutionResult(
                    status="passed",
                    exit_code=0,
                    stdout="Ran 1 test in 0.01s\n\nOK\n",
                    stderr="",
                    duration_seconds=0.05,
                    container_cleaned=True,
                    failure_category="none",
                )
            return TestExecutionResult(
                status="failed",
                exit_code=1,
                stdout="",
                stderr="AssertionError: False is not true\n",
                duration_seconds=0.05,
                container_cleaned=True,
                failure_category="test_failure",
            )

    combined_diff = (
        "diff --git a/server.py b/server.py\n"
        "--- a/server.py\n"
        "+++ b/server.py\n"
        "@@ -1,3 +1,3 @@\n"
        " from flask import Flask\n"
        " def check():\n"
        "-    return False\n"
        "+    return True\n"
        "diff --git a/tests/test_server.py b/tests/test_server.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_server.py\n"
        "@@ -0,0 +1,5 @@\n"
        "+import unittest\n"
        "+import server\n"
        "+class T(unittest.TestCase):\n"
        "+    def test_check(self):\n"
        "+        self.assertTrue(server.check())\n"
    )
    wf = PatchExecutionWorkflow(
        settings=ExecutionSettings(max_attempts=1),
        runner=_DiffFakeRunner(),  # type: ignore[arg-type]
        hybrid_provisioner=hybrid,
    )
    # Pre-approve any context created under the deterministic resolution key
    plan = FixPlan(
        proposed_change="return True",
        changes=(
            PlannedChange(path="server.py", change_type="modify", symbol_name="check", reason="fix"),
            PlannedChange(path="tests/test_server.py", change_type="create_test", symbol_name="T", reason="regression test"),
        ),
    )
    report = wf.run(
        repository_id=repo_id,
        source_workspace=repo_dir,
        expected_commit_sha=commit_sha,
        patch=CandidatePatch(unified_diff=combined_diff, rationale="fix"),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="fix check", category="bug", keywords=("check",)),
        plan=plan,
        evidence=(),
    )
    # Approve the workflow's exact resolution-key context and re-run to verify base + patched share env
    for _ in range(3):
        pending = hitl.list_requests(status_filter="pending")
        if not pending:
            break
        for p in pending:
            hitl.decide(p.action_approval_id, decision="approved", actor="reviewer", reason="ok")
        report = wf.run(
            repository_id=repo_id,
            source_workspace=repo_dir,
            expected_commit_sha=commit_sha,
            patch=CandidatePatch(unified_diff=combined_diff, rationale="fix"),
            issue_analysis=IssueAnalysis(outcome="actionable", summary="fix check", category="bug", keywords=("check",)),
            plan=plan,
            evidence=(),
        )

    assert report.final_status == "success", repr(report)
    assert len(seen_env_paths) >= 2
    assert len(set(seen_env_paths)) == 1
    assert seen_env_paths[0] is not None


def test_16_no_arbitrary_setup_py_execution(tmp_path: Path) -> None:
    marker = tmp_path / "pwned.txt"
    _write_files(
        tmp_path,
        {
            "setup.py": (
                f"from pathlib import Path\n"
                f"Path({str(marker)!r}).write_text('executed')\n"
                "raise RuntimeError('should never execute')\n"
            ),
            "server.py": "from flask import Flask\n",
        },
    )
    parsed = PythonDependencyManifestParser().parse(tmp_path)
    assert not marker.exists()
    assert any(d.normalized_name == "flask" for d in parsed.runtime_deps)
