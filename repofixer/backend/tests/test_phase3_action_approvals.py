"""Phase 3 tests: centralized HITL action-approval system, audit trail, binding, and provisioning resume."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import zipfile
from uuid import uuid4

import pytest

from app.api.action_approvals import ActionApprovalService, build_dependency_items_from_manifest
from app.core.config import DependencyProvisioningSettings
from app.core.errors import ApprovalError
from app.execution.dependencies import PythonDependencyManifestParser
from app.execution.hybrid_provisioner import HybridDependencyProvisioner
from app.execution.provisioner import BuilderEnvironmentProfile
from app.execution.wheel_downloader import IsolatedWheelDownloader, WheelDownloadResult
from app.execution.wheel_verifier import IndependentWheelVerifier, VerifiedOfflineProvisioner
from app.models.action_approval import ActionDependencyItem, SqliteActionApprovalStore


def _make_wheel(directory: Path, name: str, version: str) -> tuple[Path, str]:
    path = directory / f"{name}-{version}-py3-none-any.whl"
    dist_info = f"{name}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{name}/__init__.py", "ok = True\n")
        zf.writestr(f"{dist_info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        zf.writestr(f"{dist_info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        zf.writestr(f"{dist_info}/RECORD", "")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _profile() -> BuilderEnvironmentProfile:
    return BuilderEnvironmentProfile(
        python_abi="cp312-cp312",
        python_version="3.12.0",
        cpu_arch="x86_64",
        sys_platform="linux",
        os_name="posix",
        pip_version="24.0",
    )


def test_action_approval_lifecycle_audit_trail_and_binding(tmp_path: Path) -> None:
    store = SqliteActionApprovalStore(tmp_path / "repofixer.db")
    svc = ActionApprovalService(store)
    repo_id = uuid4()
    commit = "a" * 40
    deps = (
        ActionDependencyItem(
            package_name="pytest",
            normalized_name="pytest",
            version_spec="==8.3.0",
            source="requirements.txt",
            hashes=("sha256:" + "1" * 64,),
            purpose="test",
        ),
    )

    # 1. Create request -> pending + initial audit event
    req, created = svc.request_action(
        repository_id=repo_id,
        execution_context_id="run-1",
        commit_sha=commit,
        action_type="dependency_download",
        requested_action="Download pytest==8.3.0",
        purpose="Run repository test suite",
        dependencies=deps,
        network_targets=("pypi.org:443",),
    )
    assert created is True
    assert req.status == "pending"

    # Duplicate request reuses same active record
    req_dup, created_dup = svc.request_action(
        repository_id=repo_id,
        execution_context_id="run-1",
        commit_sha=commit,
        action_type="dependency_download",
        requested_action="Download pytest==8.3.0",
        purpose="Run repository test suite",
        dependencies=deps,
        network_targets=("pypi.org:443",),
    )
    assert created_dup is False
    assert req_dup.action_approval_id == req.action_approval_id

    # Pending blocks execution
    with pytest.raises(ApprovalError, match="pending"):
        svc.verify_for_execution(
            req.action_approval_id,
            repository_id=repo_id,
            execution_context_id="run-1",
            commit_sha=commit,
            action_type="dependency_download",
            dependencies=deps,
            network_targets=("pypi.org:443",),
        )

    # Approve -> binding checks prevent unrelated package/repo/context/command reuse
    approved = svc.decide(req.action_approval_id, decision="approved", actor="reviewer-1", reason="looks safe")
    assert approved.status == "approved"

    with pytest.raises(ApprovalError, match="binding mismatch"):
        svc.verify_for_execution(
            req.action_approval_id,
            repository_id=repo_id,
            execution_context_id="run-1",
            commit_sha=commit,
            action_type="dependency_download",
            dependencies=(
                ActionDependencyItem(
                    package_name="evil-pkg",
                    normalized_name="evil-pkg",
                    version_spec="==1.0.0",
                    source="requirements.txt",
                    purpose="test",
                ),
            ),
            network_targets=("pypi.org:443",),
        )

    with pytest.raises(ApprovalError, match="binding mismatch"):
        svc.verify_for_execution(
            req.action_approval_id,
            repository_id=uuid4(),
            execution_context_id="run-1",
            commit_sha=commit,
            action_type="dependency_download",
            dependencies=deps,
            network_targets=("pypi.org:443",),
        )

    # Revoke approved -> blocks execution + recorded in append-only audit trail
    revoked = svc.decide(req.action_approval_id, decision="revoked", actor="reviewer-1", reason="changed mind")
    assert revoked.status == "revoked"
    with pytest.raises(ApprovalError, match="revoked"):
        svc.verify_for_execution(
            req.action_approval_id,
            repository_id=repo_id,
            execution_context_id="run-1",
            commit_sha=commit,
            action_type="dependency_download",
            dependencies=deps,
            network_targets=("pypi.org:443",),
        )

    trail = svc.list_audit_events(req.action_approval_id)
    assert [(e.from_status, e.to_status, e.actor) for e in trail] == [
        (None, "pending", "system"),
        ("pending", "approved", "reviewer-1"),
        ("approved", "revoked", "reviewer-1"),
    ]


def test_action_approval_reject_expiry_and_other_action_types(tmp_path: Path) -> None:
    store = SqliteActionApprovalStore(tmp_path / "repofixer.db")
    svc = ActionApprovalService(store)
    repo_id = uuid4()
    commit = "b" * 40

    # Rejection blocks docker_image_pull
    pull_req, _ = svc.request_action(
        repository_id=repo_id,
        execution_context_id="run-2",
        commit_sha=commit,
        action_type="docker_image_pull",
        requested_action="Pull pinned python:3.12-slim",
        purpose="Provision container",
        docker_image="python:3.12-slim@sha256:" + "0" * 64,
    )
    rejected = svc.decide(pull_req.action_approval_id, decision="rejected", actor="sec-ops", reason="no pulls")
    assert rejected.status == "rejected"
    with pytest.raises(ApprovalError, match="rejected"):
        svc.verify_for_execution(
            pull_req.action_approval_id,
            repository_id=repo_id,
            execution_context_id="run-2",
            commit_sha=commit,
            action_type="docker_image_pull",
            docker_image="python:3.12-slim@sha256:" + "0" * 64,
        )

    # Expiry blocks risky_command
    cmd_req, _ = svc.request_action(
        repository_id=repo_id,
        execution_context_id="run-2",
        commit_sha=commit,
        action_type="risky_command",
        requested_action="Run custom migration script",
        purpose="One-off verification",
        command=("python3", "scripts/migrate.py"),
        ttl_seconds=10,
    )
    # Force expires_at into the past in SQLite payload_json
    expired_payload = cmd_req.model_copy(update={"expires_at": datetime.now(timezone.utc) - timedelta(seconds=5)})
    with store._connect() as conn:
        conn.execute(
            "UPDATE action_approvals SET expires_at = ?, payload_json = ? WHERE action_approval_id = ?",
            (expired_payload.expires_at.isoformat(), expired_payload.model_dump_json(), str(cmd_req.action_approval_id)),
        )
    fetched = svc.get_request(cmd_req.action_approval_id)
    assert fetched.status == "expired"
    with pytest.raises(ApprovalError, match="expired"):
        svc.verify_for_execution(
            cmd_req.action_approval_id,
            repository_id=repo_id,
            execution_context_id="run-2",
            commit_sha=commit,
            action_type="risky_command",
            command=("python3", "scripts/migrate.py"),
        )


def test_hybrid_provisioner_hitl_gate_and_idempotent_resume(tmp_path: Path) -> None:
    wheels_dir = tmp_path / "dl"
    wheels_dir.mkdir()
    good_wheel, good_sha = _make_wheel(wheels_dir, "demo_pkg", "1.0.0")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "app"\nversion = "0.1.0"\ndependencies = ["demo-pkg==1.0.0"]\n',
        encoding="utf-8",
    )
    (repo / "uv.lock").write_text(
        "\n".join(
            [
                "version = 1",
                "[[package]]",
                'name = "app"',
                'version = "0.1.0"',
                'dependencies = [{ name = "demo-pkg" }]',
                "[[package]]",
                'name = "demo-pkg"',
                'version = "1.0.0"',
                'source = { registry = "https://pypi.org/simple" }',
                f'wheels = [{{ url = "https://files.pythonhosted.org/a.whl", hash = "sha256:{good_sha}" }}]',
            ]
        ),
        encoding="utf-8",
    )
    parsed = PythonDependencyManifestParser().parse(repo)
    discovered = build_dependency_items_from_manifest(parsed)
    assert len(discovered) == 1
    assert discovered[0].normalized_name == "demo-pkg"
    assert discovered[0].version_spec == "==1.0.0"
    assert discovered[0].source == "uv.lock"
    assert discovered[0].hashes == (f"sha256:{good_sha}",)

    dl_calls = 0

    class _CountingDownloader(IsolatedWheelDownloader):
        def download(self, p, *, extra_requirements=()) -> WheelDownloadResult:  # type: ignore[override]
            nonlocal dl_calls
            dl_calls += 1
            return WheelDownloadResult(
                status="downloaded",
                error_code="none",
                wheel_paths=(good_wheel,),
                requirements_used=p.resolved_requirements,
            )

    class _FakeInst:
        def install_verified(self, *, manifest_dir, verified_wheels_dir, staging_deps_dir, settings):
            (staging_deps_dir / "demo_pkg").mkdir(parents=True, exist_ok=True)
            (staging_deps_dir / "demo_pkg" / "__init__.py").write_text("ok = True\n", encoding="utf-8")
            return 0, "installed", "", False

    settings = DependencyProvisioningSettings(
        allow_network_provisioning=True,
        cache_root=tmp_path / "cache",
        wheelhouse_cache_root=tmp_path / "wh_cache",
    )
    verifier = IndependentWheelVerifier()
    offline_prov = VerifiedOfflineProvisioner(settings=settings, verifier=verifier, installer=_FakeInst())
    offline_prov._probed_by_digest[settings.builder_image] = _profile()

    hitl = ActionApprovalService(SqliteActionApprovalStore(tmp_path / "repofixer.db"))
    hybrid = HybridDependencyProvisioner(
        settings=settings,
        wheel_downloader=_CountingDownloader(settings=settings),
        verifier=verifier,
        verified_provisioner=offline_prov,
        action_approval_service=hitl,
    )

    repo_id = str(uuid4())
    commit_sha = "c" * 40

    # 1. Blocked while pending -> downloader is NOT called
    blocked = hybrid.provision(
        parsed,
        repository_id=repo_id,
        commit_sha=commit_sha,
        execution_context_id="ctx-1",
        pin_lease=False,
    )
    assert blocked.provisioning_result.status == "dependency_unavailable"
    assert "HITL approval required" in blocked.provisioning_result.message
    assert dl_calls == 0

    # Approve all pending requests for ctx-1
    for item in hitl.list_requests(execution_context_id="ctx-1", status_filter="pending"):
        hitl.decide(item.action_approval_id, decision="approved", actor="operator", reason="approved for test")

    # Still need to approve dependency_download and dependency_install (created sequentially on first block)
    resumed1 = hybrid.provision(
        parsed,
        repository_id=repo_id,
        commit_sha=commit_sha,
        execution_context_id="ctx-1",
        pin_lease=False,
    )
    if resumed1.provisioning_result.status == "dependency_unavailable":
        for item in hitl.list_requests(execution_context_id="ctx-1", status_filter="pending"):
            hitl.decide(item.action_approval_id, decision="approved", actor="operator", reason="approved for test")
        resumed1 = hybrid.provision(
            parsed,
            repository_id=repo_id,
            commit_sha=commit_sha,
            execution_context_id="ctx-1",
            pin_lease=False,
        )
    if resumed1.provisioning_result.status == "dependency_unavailable":
        for item in hitl.list_requests(execution_context_id="ctx-1", status_filter="pending"):
            hitl.decide(item.action_approval_id, decision="approved", actor="operator", reason="approved for test")
        resumed1 = hybrid.provision(
            parsed,
            repository_id=repo_id,
            commit_sha=commit_sha,
            execution_context_id="ctx-1",
            pin_lease=False,
        )

    assert resumed1.provisioning_result.status == "provisioned"
    assert dl_calls == 1

    # 2. Re-running after approval/consumption resumes via verified cache without duplicating download
    resumed2 = hybrid.provision(
        parsed,
        repository_id=repo_id,
        commit_sha=commit_sha,
        execution_context_id="ctx-1",
        pin_lease=False,
    )
    assert resumed2.provisioning_result.status == "cache_hit"
    assert dl_calls == 1


def test_action_approval_fastapi_endpoints(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from app.api.app import create_app
    from app.core.config import ApprovalSettings

    db_path = tmp_path / "repofixer.db"
    app = create_app(
        approval_settings=ApprovalSettings(db_path=db_path),
        api_token="test-token",
        load_env=False,
    )
    client = TestClient(app)
    svc: ActionApprovalService = app.state.action_approval_service
    repo_id = uuid4()
    req, _ = svc.request_action(
        repository_id=repo_id,
        execution_context_id="ctx-api",
        commit_sha="d" * 40,
        action_type="dependency_download",
        requested_action="Download requests==2.32.0",
        purpose="Test API HITL",
        dependencies=(
            ActionDependencyItem(
                package_name="requests",
                normalized_name="requests",
                version_spec="==2.32.0",
                source="requirements.txt",
                purpose="runtime",
            ),
        ),
    )

    assert client.get("/api/v1/action-approvals").status_code == 401
    headers = {"Authorization": "Bearer test-token"}

    listed = client.get("/api/v1/action-approvals?status=pending", headers=headers)
    assert listed.status_code == 200
    assert any(item["action_approval_id"] == str(req.action_approval_id) for item in listed.json()["items"])

    approved = client.post(
        f"/api/v1/action-approvals/{req.action_approval_id}/decision",
        headers=headers,
        json={"decision": "approved", "reason": "verified"},
    )
    assert approved.status_code == 200
    assert approved.json()["request"]["status"] == "approved"
    assert len(approved.json()["audit_trail"]) == 2

    revoked = client.post(
        f"/api/v1/action-approvals/{req.action_approval_id}/decision",
        headers=headers,
        json={"decision": "revoked", "reason": "revoked via api"},
    )
    assert revoked.status_code == 200
    assert revoked.json()["request"]["status"] == "revoked"

    invalid = client.post(
        f"/api/v1/action-approvals/{req.action_approval_id}/decision",
        headers=headers,
        json={"decision": "approved", "reason": "should fail"},
    )
    assert invalid.status_code == 409


def test_consumed_approval_allows_new_pending_request_for_same_context(tmp_path: Path) -> None:
    db_path = tmp_path / "consumed_hitl.db"
    service = ActionApprovalService(SqliteActionApprovalStore(db_path))
    repo_id = uuid4()
    commit_sha = "c" * 40

    first, created_first = service.request_action(
        repository_id=repo_id,
        execution_context_id="ctx-same",
        commit_sha=commit_sha,
        action_type="external_network",
        requested_action="Allow PyPI access",
        purpose="Download wheels",
        network_targets=("pypi.org:443", "files.pythonhosted.org:443"),
    )
    assert created_first is True
    service.decide(first.action_approval_id, actor="operator", decision="approved", reason="ok")
    service.mark_consumed(first.action_approval_id, reason="completed")

    second, created_second = service.request_action(
        repository_id=repo_id,
        execution_context_id="ctx-same",
        commit_sha=commit_sha,
        action_type="external_network",
        requested_action="Allow PyPI access",
        purpose="Download wheels",
        network_targets=("pypi.org:443", "files.pythonhosted.org:443"),
    )
    assert created_second is True
    assert second.action_approval_id != first.action_approval_id
    assert second.status == "pending"
