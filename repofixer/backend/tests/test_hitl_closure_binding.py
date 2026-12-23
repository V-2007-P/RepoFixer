"""Security tests for full transitive dependency closure binding in HITL approvals."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from app.agents.models import CandidatePatch, FixPlan, IssueAnalysis, PlannedChange
from app.api.action_approvals import ActionApprovalService
from app.core.config import DependencyProvisioningSettings, ExecutionSettings
from app.execution.dependencies import PythonDependencyManifestParser
from app.execution.docker_runner import DockerExecutionConfig, TestExecutionResult
from app.execution.hybrid_provisioner import HybridDependencyProvisioner
from app.execution.provisioner import BuilderEnvironmentProfile, ProvisioningResult, PythonEnvironmentProvisioner
from app.execution.pypi_resolver import PyPIWheelClosureResolver
from app.execution.wheel_downloader import WheelDownloadResult
from app.execution.wheel_verifier import IndependentWheelVerifier, WheelVerificationPolicy
from app.execution.workflow import PatchExecutionWorkflow
from app.models.action_approval import (
    ActionDependencyItem,
    SqliteActionApprovalStore,
    compute_action_binding_digest,
)


def _make_wheel(whl_dir: Path, name: str, version: str, *, extra_byte: bytes = b"") -> tuple[Path, str]:
    whl = whl_dir / f"{name.lower()}-{version}-py3-none-any.whl"
    dist_info = f"{name.lower()}-{version}.dist-info"
    fixed_dt = (2026, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(whl, "w") as zf:
        for arcname, content in (
            (f"{name.lower()}/__init__.py", f"__version__ = {version!r}\n" + extra_byte.decode("latin1")),
            (f"{dist_info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"),
            (f"{dist_info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"),
            (f"{dist_info}/RECORD", ""),
        ):
            zi = zipfile.ZipInfo(arcname, date_time=fixed_dt)
            zf.writestr(zi, content)
    sha = hashlib.sha256(whl.read_bytes()).hexdigest()
    return whl, sha


def _closure_items(*, transitive_version: str = "3.1.9", transitive_sha: str = "a" * 64) -> tuple[ActionDependencyItem, ...]:
    return (
        ActionDependencyItem(
            package_name="Flask",
            normalized_name="flask",
            version_spec="==3.1.3",
            source="https://files.pythonhosted.org/packages/flask-3.1.3-py3-none-any.whl",
            hashes=("sha256:" + "1" * 64,),
            purpose="runtime (AST: server.py:1)",
            resolved_version="3.1.3",
            wheel_filename="flask-3.1.3-py3-none-any.whl",
            wheel_sha256="1" * 64,
            compatibility_tags="py3-none-any",
            relationship="direct",
            parent_or_reason="runtime (AST: server.py:1)",
            provenance_status="available",
        ),
        ActionDependencyItem(
            package_name="Werkzeug",
            normalized_name="werkzeug",
            version_spec=f"=={transitive_version}",
            source=f"https://files.pythonhosted.org/packages/werkzeug-{transitive_version}-py3-none-any.whl",
            hashes=(f"sha256:{transitive_sha}",),
            purpose="transitive of Flask==3.1.3",
            resolved_version=transitive_version,
            wheel_filename=f"werkzeug-{transitive_version}-py3-none-any.whl",
            wheel_sha256=transitive_sha,
            compatibility_tags="py3-none-any",
            relationship="transitive",
            parent_or_reason="transitive of Flask==3.1.3",
            provenance_status="available",
        ),
    )


def test_1_changing_transitive_version_changes_binding_digest() -> None:
    repo_id = uuid4()
    d1 = compute_action_binding_digest(
        repository_id=repo_id,
        execution_context_id="ctx-1",
        commit_sha="a" * 40,
        action_type="dependency_download",
        dependencies=_closure_items(transitive_version="3.1.8"),
    )
    d2 = compute_action_binding_digest(
        repository_id=repo_id,
        execution_context_id="ctx-1",
        commit_sha="a" * 40,
        action_type="dependency_download",
        dependencies=_closure_items(transitive_version="3.1.9"),
    )
    assert d1 != d2


def test_2_changing_wheel_hash_changes_binding_digest() -> None:
    repo_id = uuid4()
    d1 = compute_action_binding_digest(
        repository_id=repo_id,
        execution_context_id="ctx-1",
        commit_sha="a" * 40,
        action_type="dependency_download",
        dependencies=_closure_items(transitive_sha="a" * 64),
    )
    d2 = compute_action_binding_digest(
        repository_id=repo_id,
        execution_context_id="ctx-1",
        commit_sha="a" * 40,
        action_type="dependency_download",
        dependencies=_closure_items(transitive_sha="b" * 64),
    )
    assert d1 != d2


def _setup_provisioner(tmp_path: Path, *, closure_items: tuple[ActionDependencyItem, ...], extra_download_wheel: bool = False):
    hitl = ActionApprovalService(SqliteActionApprovalStore(tmp_path / "hitl.db"))
    cache_root = tmp_path / "cache"
    settings = DependencyProvisioningSettings(cache_root=cache_root, allow_network_provisioning=True)
    verified_calls = {"count": 0}

    class _Resolver:
        def __init__(self) -> None:
            self.items = closure_items

        def resolve_closure(self, parsed, *, profile):
            return self.items

    resolver = _Resolver()

    class _Downloader:
        def download(self, parsed, *, extra_requirements=()):
            whl_dir = tmp_path / "dl"
            whl_dir.mkdir(parents=True, exist_ok=True)
            paths = []
            for item in resolver.items:
                whl, _ = _make_wheel(whl_dir, item.normalized_name, item.resolved_version)
                paths.append(whl)
            if extra_download_wheel:
                rogue, _ = _make_wheel(whl_dir, "roguepkg", "0.0.1")
                paths.append(rogue)
            return WheelDownloadResult(
                status="downloaded",
                staging_dir=whl_dir,
                wheel_paths=tuple(paths),
                requirements_used=parsed.resolved_requirements,
            )

    class _VerifiedProv:
        def _get_builder_profile(self):
            return BuilderEnvironmentProfile(
                python_abi="cp312",
                cpu_arch="aarch64",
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
            verified_calls["count"] += 1
            cache_key = str(kwargs.get("cache_key") or "verified-env")
            env_dir = cache_root / "envs" / cache_key / "site-packages"
            env_dir.mkdir(parents=True, exist_ok=True)
            return ProvisioningResult(
                status="provisioned",
                cache_key=cache_key,
                site_packages_path=env_dir,
                requirements_used=(),
            )

    offline = PythonEnvironmentProvisioner(settings=settings.model_copy(update={"allow_network_provisioning": False}))
    hybrid = HybridDependencyProvisioner(
        settings=settings,
        offline_provisioner=offline,
        wheel_downloader=_Downloader(),  # type: ignore[arg-type]
        verified_provisioner=_VerifiedProv(),  # type: ignore[arg-type]
        verifier=IndependentWheelVerifier(WheelVerificationPolicy()),
        action_approval_service=hitl,
        closure_resolver=resolver,
    )
    return hybrid, hitl, resolver, verified_calls


def test_3_unapproved_transitive_wheel_blocks_install(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "server.py").write_text("from flask import Flask\n", encoding="utf-8")
    parsed = PythonDependencyManifestParser().parse(repo)

    dl_dir = tmp_path / "expected"
    dl_dir.mkdir()
    _, flask_sha = _make_wheel(dl_dir, "flask", "3.1.3")
    _, werk_sha = _make_wheel(dl_dir, "werkzeug", "3.1.9")
    items = (
        _closure_items()[0].model_copy(update={"wheel_sha256": flask_sha, "hashes": (f"sha256:{flask_sha}",)}),
        _closure_items()[1].model_copy(update={"wheel_sha256": werk_sha, "hashes": (f"sha256:{werk_sha}",)}),
    )
    hybrid, hitl, _, verified_calls = _setup_provisioner(tmp_path, closure_items=items, extra_download_wheel=True)
    repo_id = str(uuid4())
    for _ in range(3):
        hybrid.provision(parsed, repository_id=repo_id, commit_sha="a" * 40, execution_context_id="ctx-rogue", pin_lease=False)
        for p in hitl.list_requests(execution_context_id="ctx-rogue", status_filter="pending"):
            hitl.decide(p.action_approval_id, decision="approved", actor="op", reason="ok")

    res = hybrid.provision(parsed, repository_id=repo_id, commit_sha="a" * 40, execution_context_id="ctx-rogue", pin_lease=False)
    assert res.provisioning_result.status == "provisioning_failed"
    assert res.provisioning_result.error_code == "wheel_hash_mismatch"
    assert "roguepkg-0.0.1-py3-none-any.whl" in (res.provisioning_result.message or "")
    assert verified_calls["count"] == 0


def test_4_modified_resolution_after_approval_is_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "server.py").write_text("from flask import Flask\n", encoding="utf-8")
    parsed = PythonDependencyManifestParser().parse(repo)

    items_v1 = _closure_items(transitive_version="3.1.8")
    hybrid, hitl, resolver, verified_calls = _setup_provisioner(tmp_path, closure_items=items_v1)
    repo_id = str(uuid4())

    # Approve external_network + dependency_download for transitive_version=3.1.8
    hybrid.provision(parsed, repository_id=repo_id, commit_sha="b" * 40, execution_context_id="ctx-mod", pin_lease=False)
    net_req = hitl.list_requests(execution_context_id="ctx-mod", status_filter="pending")[0]
    hitl.decide(net_req.action_approval_id, decision="approved", actor="op", reason="ok")

    hybrid.provision(parsed, repository_id=repo_id, commit_sha="b" * 40, execution_context_id="ctx-mod", pin_lease=False)
    dl_req = hitl.list_requests(execution_context_id="ctx-mod", status_filter="pending")[0]
    hitl.decide(dl_req.action_approval_id, decision="approved", actor="op", reason="ok")

    # Mutate resolved transitive version to 3.1.9 and try to reuse dl_req!
    resolver.items = _closure_items(transitive_version="3.1.9")
    res = hybrid.provision(
        parsed,
        repository_id=repo_id,
        commit_sha="b" * 40,
        execution_context_id="ctx-mod",
        network_approval_id=net_req.action_approval_id,
        download_approval_id=dl_req.action_approval_id,
        pin_lease=False,
    )
    assert res.provisioning_result.status == "dependency_unavailable"
    assert "binding" in (res.provisioning_result.message or "").lower()
    assert verified_calls["count"] == 0


def test_5_base_and_patched_workspaces_share_approved_snapshot(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo_dir, check=True)
    (repo_dir / "server.py").write_text("from flask import Flask\ndef check():\n    return False\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)
    commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()

    dl_dir = tmp_path / "expected"
    dl_dir.mkdir()
    _, flask_sha = _make_wheel(dl_dir, "flask", "3.1.3")
    _, werk_sha = _make_wheel(dl_dir, "werkzeug", "3.1.9")
    items = (
        _closure_items()[0].model_copy(update={"wheel_sha256": flask_sha, "hashes": (f"sha256:{flask_sha}",)}),
        _closure_items()[1].model_copy(update={"wheel_sha256": werk_sha, "hashes": (f"sha256:{werk_sha}",)}),
    )
    hybrid, hitl, _, _ = _setup_provisioner(tmp_path, closure_items=items)

    seen_env_paths: list[Path | None] = []

    class _DiffRunner:
        def run(self, workspace_path: Path, selection, config: DockerExecutionConfig) -> TestExecutionResult:
            seen_env_paths.append(config.provisioned_env_path)
            if "return True" in (workspace_path / "server.py").read_text(encoding="utf-8"):
                return TestExecutionResult(status="passed", exit_code=0, stdout="OK\n", stderr="", duration_seconds=0.05, container_cleaned=True, failure_category="none")
            return TestExecutionResult(status="failed", exit_code=1, stdout="", stderr="AssertionError\n", duration_seconds=0.05, container_cleaned=True, failure_category="test_failure")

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
    plan = FixPlan(
        proposed_change="return True",
        changes=(
            PlannedChange(path="server.py", change_type="modify", symbol_name="check", reason="fix"),
            PlannedChange(path="tests/test_server.py", change_type="create_test", symbol_name="T", reason="test"),
        ),
    )
    wf = PatchExecutionWorkflow(settings=ExecutionSettings(max_attempts=1), runner=_DiffRunner(), hybrid_provisioner=hybrid)
    repo_id = str(uuid4())
    report = wf.run(
        repository_id=repo_id,
        source_workspace=repo_dir,
        expected_commit_sha=commit_sha,
        patch=CandidatePatch(unified_diff=combined_diff, rationale="fix"),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="fix", category="bug", keywords=("check",)),
        plan=plan,
        evidence=(),
    )
    for _ in range(3):
        pending = hitl.list_requests(status_filter="pending")
        if not pending:
            break
        for p in pending:
            hitl.decide(p.action_approval_id, decision="approved", actor="op", reason="ok")
        report = wf.run(
            repository_id=repo_id,
            source_workspace=repo_dir,
            expected_commit_sha=commit_sha,
            patch=CandidatePatch(unified_diff=combined_diff, rationale="fix"),
            issue_analysis=IssueAnalysis(outcome="actionable", summary="fix", category="bug", keywords=("check",)),
            plan=plan,
            evidence=(),
        )

    assert report.final_status == "success"
    assert len(seen_env_paths) >= 2
    assert len(set(seen_env_paths)) == 1 and seen_env_paths[0] is not None


def test_6_missing_provenance_represented_accurately(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("import itsdangerous\n", encoding="utf-8")
    # Use a minimal manifest so itsdangerous is resolved without needing AST mapping for itsdangerous
    (tmp_path / "requirements.txt").write_text("itsdangerous==2.2.0\n", encoding="utf-8")
    parsed = PythonDependencyManifestParser().parse(tmp_path)
    profile = BuilderEnvironmentProfile(python_abi="cp312", cpu_arch="aarch64", sys_platform="linux", os_name="posix", pip_version="24.0")

    class _Resp:
        def __init__(self, data: dict) -> None:
            self._buf = io.BytesIO(json.dumps(data).encode("utf-8"))
            self.status = 200

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req_or_url, timeout=15):
        url = req_or_url.full_url if hasattr(req_or_url, "full_url") else str(req_or_url)
        if url.endswith("/provenance"):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]
        if url.endswith("/itsdangerous/json"):
            return _Resp(
                {
                    "info": {"name": "itsdangerous"},
                    "releases": {
                        "2.2.0": [
                            {
                                "packagetype": "bdist_wheel",
                                "filename": "itsdangerous-2.2.0-py3-none-any.whl",
                                "url": "https://files.pythonhosted.org/packages/itsdangerous-2.2.0-py3-none-any.whl",
                                "digests": {"sha256": "c6242fc49e35958c8b15141343aa660db5fc54d4f13a1db01a3f5891b98700ef"},
                            }
                        ]
                    },
                }
            )
        return _Resp({"info": {"name": "itsdangerous", "requires_dist": []}})

    with patch("app.execution.pypi_resolver.urllib.request.urlopen", side_effect=_fake_urlopen):
        closure = PyPIWheelClosureResolver().resolve_closure(parsed, profile=profile)

    assert len(closure) == 1
    assert closure[0].provenance_status == "unavailable"
    assert closure[0].wheel_sha256 == "c6242fc49e35958c8b15141343aa660db5fc54d4f13a1db01a3f5891b98700ef"
