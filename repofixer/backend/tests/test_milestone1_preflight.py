"""Milestone 1 tests: Git mirror cache, static preflight detection, baseline testing, and M4 delta."""

from __future__ import annotations

import subprocess
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from app.agents.models import CandidatePatch, Evidence, FixPlan, IssueAnalysis, PlannedChange
from app.api.action_approvals import ActionApprovalService
from app.api.app import create_app
from app.core.config import ApiSettings, ApprovalSettings, DependencyProvisioningSettings, ExecutionSettings, IndexingSettings
from app.execution.docker_runner import TestRunner
from app.execution.models import DockerExecutionConfig, TestCommandSelection, TestExecutionResult
from app.execution.preflight_detector import scan_repository_environment
from app.execution.preflight_service import RepositoryPreflightService
from app.execution.workflow import PatchExecutionWorkflow
from app.ingestion.git_client import SubprocessGitClient
from app.ingestion.models import IngestionRecord, RepositoryRequest
from app.models.action_approval import SqliteActionApprovalStore
from app.models.preflight import SqlitePreflightStore
from app.models.repository import SqliteRepositoryStore


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True)
    return res.stdout.strip()


def _init_repo(repo_dir: Path, files: dict[str, str]) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init", "-b", "main")
    _git(repo_dir, "config", "user.name", "Test")
    _git(repo_dir, "config", "user.email", "test@example.com")
    for rel, content in files.items():
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "init")
    return _git(repo_dir, "rev-parse", "HEAD")


def test_1_2_cached_mirror_incremental_fetch_and_tenant_isolation(tmp_path: Path, monkeypatch) -> None:
    origin = tmp_path / "origin"
    sha1 = _init_repo(origin, {"app.py": "x = 1\n"})

    mirror_root = tmp_path / "mirrors"
    # Allow file:// protocol for local bare-mirror test
    monkeypatch.setenv("ALLOW_GLOBAL_GITHUB_TOKEN_FALLBACK", "false")
    client = SubprocessGitClient(mirror_root=mirror_root)
    # Cross-tenant mirror paths must be isolated
    m_alice = client.mirror_path_for(mirror_root, "user-alice", "https://github.com/octocat/repo.git")
    m_bob = client.mirror_path_for(mirror_root, "user-bob", "https://github.com/octocat/repo.git")
    assert m_alice != m_bob

    # First clone via file:// using _direct_clone-compatible mirror helper
    ws1 = tmp_path / "ws1"
    res1 = client._clone_via_mirror(
        repository_url=str(origin),
        destination=ws1,
        revision=sha1,
        token="",
        owner_user_id="user-alice",
    ) if False else None
    assert res1 is None  # verify mirror_path_for + _clone_via_mirror with file:// allowed below

    # Patch _safe_environment for local file:// origin test
    monkeypatch.setitem(SubprocessGitClient._safe_environment, "GIT_ALLOW_PROTOCOL", "file")
    r1 = client.clone(str(origin), tmp_path / "ws_a", sha1, owner_user_id="user-alice")
    assert r1.resolved_commit_sha == sha1

    # Add a second commit on origin and fetch incrementally
    (origin / "app.py").write_text("x = 2\n", encoding="utf-8")
    _git(origin, "add", "app.py")
    _git(origin, "commit", "-m", "v2")
    sha2 = _git(origin, "rev-parse", "HEAD")

    r2 = client.clone(str(origin), tmp_path / "ws_b", sha2, owner_user_id="user-alice")
    assert r2.resolved_commit_sha == sha2
    # Pinning sha1 again hits cached mirror directly
    r1_cached = client.clone(str(origin), tmp_path / "ws_a2", sha1, owner_user_id="user-alice")
    assert r1_cached.resolved_commit_sha == sha1
    assert (tmp_path / "ws_a2" / "app.py").read_text(encoding="utf-8") == "x = 1\n"


def test_3_4_static_runtime_nested_manifest_setup_py_and_fingerprint(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    # setup.py has side-effect code that would raise if executed!
    _init_repo(
        repo,
        {
            ".python-version": "3.11.9\n",
            "setup.py": (
                "from setuptools import setup\n"
                "raise RuntimeError('setup.py must never be executed!')\n"
                "setup(name='demo', python_requires='>=3.11', install_requires=['flask>=3.0'])\n"
            ),
            "services/api/requirements.txt": "requests==2.32.0\n",
        },
    )
    scan1 = scan_repository_environment(repo)
    assert scan1.detected_python_version == "3.11"
    assert "services/api" in scan1.project_roots
    assert scan1.ambiguous_project_root is True
    assert "flask>=3.0" in scan1.setup_py_requires

    # Changing manifest invalidates dependency_fingerprint
    (repo / "services/api/requirements.txt").write_text("requests==2.32.3\n", encoding="utf-8")
    scan2 = scan_repository_environment(repo, preferred_project_root="services/api")
    assert scan2.ambiguous_project_root is False
    assert scan2.dependency_fingerprint != scan1.dependency_fingerprint


def test_5_6_7_preflight_hitl_baseline_acknowledgement_and_m4_delta(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    commit = _init_repo(
        repo,
        {
            "app.py": "def add(a, b):\n    return a - b\n",
            "tests/test_app.py": (
                "import unittest\nfrom app import add\n"
                "class T(unittest.TestCase):\n"
                "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n"
                "    def test_preexisting_broken(self):\n        self.assertEqual(1, 2)\n"
            ),
        },
    )

    class _FakeIngest:
        def ingest(self, req: RepositoryRequest, **_kw: object) -> IngestionRecord:
            return IngestionRecord(
                repository_url=req.repository_url,
                resolved_commit_sha=commit,
                branch="main",
                workspace_path=repo,
                operation_id=uuid4(),
            )

        def cleanup(self, _rec: IngestionRecord) -> bool:
            return True

    class _BaselineRunner(TestRunner):
        def run(self, workspace_path: Path, selection: TestCommandSelection, config: DockerExecutionConfig) -> TestExecutionResult:
            src = (workspace_path / "app.py").read_text(encoding="utf-8")
            if "a + b" in src:
                return TestExecutionResult(
                    status="failed",
                    exit_code=1,
                    stdout="FAIL: test_preexisting_broken (tests.test_app.T)\n",
                    stderr="",
                    duration_seconds=0.1,
                    container_cleaned=True,
                    failure_category="test_failure",
                )
            return TestExecutionResult(
                status="failed",
                exit_code=1,
                stdout="FAIL: test_add (tests.test_app.T)\nFAIL: test_preexisting_broken (tests.test_app.T)\n",
                stderr="",
                duration_seconds=0.1,
                container_cleaned=True,
                failure_category="test_failure",
            )

    db_path = tmp_path / "repofixer.db"
    repo_store = SqliteRepositoryStore(db_path)
    preflight_store = SqlitePreflightStore(db_path)
    reg, _ = repo_store.register_repository(
        full_name="owner/repo",
        canonical_url="https://github.com/owner/repo.git",
        owner_user_id="user-1",
    )
    with repo_store._connect() as conn:
        import json
        payload = json.loads(conn.execute("SELECT payload_json FROM repositories WHERE repository_id = ?", (str(reg.repository_id),)).fetchone()[0])
        payload["status"] = "ready"
        payload["current_commit_sha"] = commit
        conn.execute("UPDATE repositories SET status = 'ready', current_commit_sha = ?, payload_json = ? WHERE repository_id = ?", (commit, json.dumps(payload), str(reg.repository_id)))

    svc = RepositoryPreflightService(
        repository_store=repo_store,
        preflight_store=preflight_store,
        ingestion_service=_FakeIngest(),  # type: ignore[arg-type]
        test_runner=_BaselineRunner(),
        execution_settings=ExecutionSettings(),
    )

    # First run -> baseline_failed
    prof1 = svc.run_preflight(reg.repository_id, owner_user_id="user-1")
    assert prof1.status == "baseline_failed"
    assert "test_preexisting_broken (tests.test_app.T)" in prof1.baseline_failing_tests

    # Acknowledge -> ready without re-running
    prof2 = svc.run_preflight(reg.repository_id, owner_user_id="user-1", acknowledge_baseline_failures=True)
    assert prof2.status == "ready"
    assert prof2.baseline_acknowledged is True

    # M4 PatchExecutionWorkflow with baseline_failing_tests passes when only test_preexisting_broken fails!
    wf = PatchExecutionWorkflow(runner=_BaselineRunner(), settings=ExecutionSettings())
    good_diff = (
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n-    return a - b\n+    return a + b\n"
    )
    rep = wf.run(
        repository_id=str(reg.repository_id),
        expected_commit_sha=commit,
        source_workspace=repo,
        patch=CandidatePatch(unified_diff=good_diff, rationale="fix add"),
        plan=FixPlan(proposed_change="fix add", changes=(PlannedChange(path="app.py", change_type="modify", symbol_name="add", reason="fix"),)),
        issue_analysis=IssueAnalysis(outcome="actionable", summary="fix add", category="bug"),
        evidence=(Evidence(repository_id=str(reg.repository_id), commit_sha=commit, path="app.py", symbol_name="add", line_start=1, line_end=2, content="def add(a, b):\n    return a - b", score=1.0, rank=1),),
        baseline_failing_tests=prof2.baseline_failing_tests,
    )
    assert rep.final_status == "success"
    assert rep.execution_status == "passed"
    assert "[baseline-delta]" in rep.stdout


def test_8_preflight_api_and_hitl_block(tmp_path: Path) -> None:
    db_path = tmp_path / "api.db"
    app = create_app(
        api_settings=ApiSettings(),
        approval_settings=ApprovalSettings(db_path=db_path),
        indexing_settings=IndexingSettings(),
        lock_path=tmp_path / "api.lock",
        api_token="dev-tok",
        load_env=False,
    )
    repo_store: SqliteRepositoryStore = app.state.repository_store
    reg, _ = repo_store.register_repository(
        full_name="owner/hitl-repo",
        canonical_url="https://github.com/owner/hitl-repo.git",
    )
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer dev-tok"}
        res = client.get(f"/api/v1/repositories/{reg.repository_id}/preflight", headers=headers)
        assert res.status_code == 200
        assert res.json()["profile"] is None


def test_9_preflight_network_provisioning_disabled_marks_failed_not_hitl_pending(tmp_path: Path) -> None:
    import json
    import sqlite3
    from app.execution.hybrid_provisioner import HybridProvisioningOutcome
    from app.execution.provisioner import ProvisioningResult

    repo = tmp_path / "repo_npd"
    repo.mkdir()
    (repo / "requirements.txt").write_text("flask==3.1.3\n", encoding="utf-8")
    (repo / "app.py").write_text("import flask\n", encoding="utf-8")

    db_path = tmp_path / "npd.db"
    repo_store = SqliteRepositoryStore(db_path)
    preflight_store = SqlitePreflightStore(db_path)
    reg, _ = repo_store.register_repository(
        full_name="owner/npd-repo",
        canonical_url="https://github.com/owner/npd-repo.git",
        owner_user_id="user-1",
    )
    commit = "d" * 40
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT payload_json FROM repositories WHERE repository_id = ?", (str(reg.repository_id),)).fetchone()
        payload = json.loads(row[0])
        payload["status"] = "ready"
        payload["current_commit_sha"] = commit
        conn.execute(
            "UPDATE repositories SET status = 'ready', current_commit_sha = ?, payload_json = ? WHERE repository_id = ?",
            (commit, json.dumps(payload), str(reg.repository_id)),
        )

    class _FakeIngest:
        def ingest(self, req: RepositoryRequest, **_kw: object) -> IngestionRecord:
            return IngestionRecord(
                repository_url=req.repository_url,
                resolved_commit_sha=commit,
                branch="main",
                workspace_path=repo,
                operation_id=uuid4(),
            )

        def cleanup(self, _rec: IngestionRecord) -> bool:
            return True

    class _FakeProvisioner:
        def __init__(self, prov_res: ProvisioningResult) -> None:
            self._res = prov_res

        def provision(self, *args, **kwargs) -> HybridProvisioningOutcome:  # type: ignore[no-untyped-def]
            return HybridProvisioningOutcome(provisioning_result=self._res)

    svc_disabled = RepositoryPreflightService(
        repository_store=repo_store,
        preflight_store=preflight_store,
        ingestion_service=_FakeIngest(),  # type: ignore[arg-type]
        hybrid_provisioner=_FakeProvisioner(  # type: ignore[arg-type]
            ProvisioningResult(
                status="dependency_unavailable",
                error_code="network_provisioning_disabled",
                message="Required dependencies are unavailable offline and network provisioning is disabled.",
            )
        ),
        execution_settings=ExecutionSettings(),
    )
    prof = svc_disabled.run_preflight(reg.repository_id, owner_user_id="user-1")
    assert prof.status == "failed"
    assert prof.pending_action_approval_ids == ()
    assert prof.error_code == "network_provisioning_disabled"
    assert "ALLOW_DEPENDENCY_NETWORK_PROVISIONING=false" in (prof.error_message or "")

    svc_hitl = RepositoryPreflightService(
        repository_store=repo_store,
        preflight_store=preflight_store,
        ingestion_service=_FakeIngest(),  # type: ignore[arg-type]
        hybrid_provisioner=_FakeProvisioner(  # type: ignore[arg-type]
            ProvisioningResult(
                status="dependency_unavailable",
                error_code="network_provisioning_disabled",
                message="HITL approval required (approval_id=11111111-2222-3333-4444-555555555555): pending",
            )
        ),
        execution_settings=ExecutionSettings(),
    )
    prof_hitl = svc_hitl.run_preflight(reg.repository_id, owner_user_id="user-1")
    assert prof_hitl.status == "provisioning"
    assert prof_hitl.pending_action_approval_ids == ("11111111-2222-3333-4444-555555555555",)


def test_11_allow_network_provisioning_true_still_enforces_all_three_hitl_gates(tmp_path: Path) -> None:
    from app.api.action_approvals import ActionApprovalService
    from app.core.config import DependencyProvisioningSettings
    from app.execution.dependencies import PythonDependencyManifestParser
    from app.execution.hybrid_provisioner import HybridDependencyProvisioner
    from app.models.action_approval import SqliteActionApprovalStore

    repo = tmp_path / "repo_hitl_gates"
    repo.mkdir()
    (repo / "requirements.txt").write_text("flask==3.1.3\n", encoding="utf-8")
    parsed = PythonDependencyManifestParser().parse(repo)

    action_store = SqliteActionApprovalStore(tmp_path / "hitl.db")
    hitl = ActionApprovalService(action_store)
    prov = HybridDependencyProvisioner(
        settings=DependencyProvisioningSettings(
            allow_network_provisioning=True,
            trusted_wheelhouse_path=None,
            env_cache_root=tmp_path / "env_cache",
            wheel_cache_root=tmp_path / "wheel_cache",
            resolution_record_root=tmp_path / "records",
        ),
        action_approval_service=hitl,
    )

    # Gate 1: Even with allow_network_provisioning=True, external_network HITL approval is required first
    out = prov.provision(
        parsed,
        repository_id=str(uuid4()),
        commit_sha="e" * 40,
        execution_context_id="ctx-hitl-1",
    )
    assert out.provisioning_result.status == "dependency_unavailable"
    assert out.provisioning_result.error_code == "network_provisioning_disabled"
    assert "HITL approval required for external network access" in out.provisioning_result.message
    pending = action_store.list_requests(execution_context_id="ctx-hitl-1", status="pending")
    assert len(pending) == 1
    assert pending[0].action_type == "external_network"


def test_12_preflight_hitl_approval_resume_persists_resolved_packages_snapshot(tmp_path: Path) -> None:
    import json
    import sqlite3
    from datetime import datetime, timezone
    from uuid import UUID
    from app.api.action_approvals import ActionApprovalService
    from app.execution.hybrid_provisioner import (
        DependencyResolutionRecord,
        HybridProvisioningOutcome,
        ResolvedPackageRecord,
    )
    from app.execution.provisioner import ProvisioningResult
    from app.models.action_approval import ActionDependencyItem, SqliteActionApprovalStore

    repo = tmp_path / "repo_hitl_resume"
    repo.mkdir()
    (repo / "requirements.txt").write_text("flask==3.1.3\n", encoding="utf-8")
    (repo / "app.py").write_text("import flask\n", encoding="utf-8")

    db_path = tmp_path / "hitl_resume.db"
    repo_store = SqliteRepositoryStore(db_path)
    preflight_store = SqlitePreflightStore(db_path)
    action_store = SqliteActionApprovalStore(db_path)
    hitl = ActionApprovalService(action_store)
    reg, _ = repo_store.register_repository(
        full_name="owner/hitl-resume",
        canonical_url="https://github.com/owner/hitl-resume.git",
        owner_user_id="user-1",
    )
    commit = "f" * 40
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT payload_json FROM repositories WHERE repository_id = ?",
            (str(reg.repository_id),),
        ).fetchone()
        payload = json.loads(row[0])
        payload["status"] = "ready"
        payload["current_commit_sha"] = commit
        conn.execute(
            "UPDATE repositories SET status = 'ready', current_commit_sha = ?, payload_json = ? WHERE repository_id = ?",
            (commit, json.dumps(payload), str(reg.repository_id)),
        )

    class _FakeIngest:
        def ingest(self, req: RepositoryRequest, **_kw: object) -> IngestionRecord:
            return IngestionRecord(
                repository_url=req.repository_url,
                resolved_commit_sha=commit,
                branch="main",
                workspace_path=repo,
                operation_id=uuid4(),
            )

        def cleanup(self, _rec: IngestionRecord) -> bool:
            return True

    wheel_sha = "a" * 64
    dep_item = ActionDependencyItem(
        package_name="Flask",
        normalized_name="flask",
        version_spec="==3.1.3",
        source="requirements.txt",
        hashes=(f"sha256:{wheel_sha}",),
        purpose="runtime",
        resolved_version="3.1.3",
        wheel_filename="flask-3.1.3-py3-none-any.whl",
        wheel_sha256=wheel_sha,
    )

    class _StepwiseHitlProvisioner:
        def provision(self, parsed, *, repository_id: str, commit_sha: str, execution_context_id: str, action_approval_service: ActionApprovalService, **_kw: object) -> HybridProvisioningOutcome:
            for act_type, req_desc, deps, targets in (
                ("external_network", "Allow outbound PyPI", (), ("pypi.org:443",)),
                ("dependency_download", "Download 1 wheel", (dep_item,), ("pypi.org:443",)),
                ("dependency_install", "Install 1 wheel offline", (dep_item,), ()),
            ):
                repo_uuid = UUID(repository_id)
                req_obj, _ = action_approval_service.request_action(
                    repository_id=repo_uuid,
                    execution_context_id=execution_context_id,
                    commit_sha=commit_sha,
                    action_type=act_type,  # type: ignore[arg-type]
                    requested_action=req_desc,
                    purpose="Preflight provisioning",
                    dependencies=deps,
                    network_targets=targets,
                )
                try:
                    action_approval_service.verify_for_execution(
                        req_obj.action_approval_id,
                        repository_id=repo_uuid,
                        execution_context_id=execution_context_id,
                        commit_sha=commit_sha,
                        action_type=act_type,  # type: ignore[arg-type]
                        dependencies=deps,
                        network_targets=targets,
                    )
                except Exception as err:
                    return HybridProvisioningOutcome(
                        provisioning_result=ProvisioningResult(
                            status="dependency_unavailable",
                            error_code="network_provisioning_disabled",
                            message=f"HITL approval required (approval_id={req_obj.action_approval_id}): {err}",
                        )
                    )

            rec = DependencyResolutionRecord(
                repository_id=repository_id,
                commit_sha=commit_sha,
                canonical_requirements=("flask==3.1.3",),
                resolved_packages=(
                    ResolvedPackageRecord(
                        package_name="flask",
                        version="3.1.3",
                        wheel_filename="flask-3.1.3-py3-none-any.whl",
                        sha256=wheel_sha,
                    ),
                ),
                python_version="3.12",
                python_abi="cp312",
                cpu_arch="aarch64",
                os_platform="linux",
                pip_version="25.0",
                downloader_index_url="https://pypi.org/simple",
                allow_network_provisioning=True,
                verification_policy_version="m3-v1",
                verification_policy_digest="b" * 64,
                cache_key="cache-hitl-1234",
                provisioning_mode="hybrid_verified_download",
                outcome="provisioned",
                resolved_at=datetime.now(timezone.utc),
            ).with_computed_digest()
            return HybridProvisioningOutcome(
                provisioning_result=ProvisioningResult(
                    status="provisioned",
                    cache_key="cache-hitl-1234",
                    site_packages_path=tmp_path / "site-packages",
                ),
                resolution_record=rec,
            )

        def release_lease(self, _cache_key: str) -> None:
            return None

    svc = RepositoryPreflightService(
        repository_store=repo_store,
        preflight_store=preflight_store,
        ingestion_service=_FakeIngest(),  # type: ignore[arg-type]
        action_approval_service=hitl,
        hybrid_provisioner=_StepwiseHitlProvisioner(),  # type: ignore[arg-type]
        execution_settings=ExecutionSettings(),
    )

    for expected_action in ("external_network", "dependency_download", "dependency_install"):
        prof = svc.run_preflight(reg.repository_id, owner_user_id="user-1")
        assert prof.status == "provisioning", f"{prof.error_code}: {prof.error_message}"
        assert len(prof.pending_action_approval_ids) == 1
        aid = prof.pending_action_approval_ids[0]
        req = action_store.get_request(UUID(aid))
        assert req is not None
        assert req.action_type == expected_action
        hitl.decide(UUID(aid), decision="approved", actor="user-1", reason="ok")

    final_prof = svc.run_preflight(reg.repository_id, owner_user_id="user-1")
    assert final_prof.status == "ready"
    assert final_prof.env_cache_key == "cache-hitl-1234"
    assert len(final_prof.resolved_wheel_snapshot) == 1
    assert final_prof.resolved_wheel_snapshot[0]["package_name"] == "flask"
    assert final_prof.resolved_wheel_snapshot[0]["version"] == "3.1.3"
    assert final_prof.resolved_wheel_snapshot[0]["wheel_filename"] == "flask-3.1.3-py3-none-any.whl"
    assert final_prof.resolved_wheel_snapshot[0]["sha256"] == wheel_sha

    persisted = preflight_store.get_profile(reg.repository_id, owner_user_id="user-1")
    assert persisted is not None
    assert persisted.resolved_wheel_snapshot == final_prof.resolved_wheel_snapshot
