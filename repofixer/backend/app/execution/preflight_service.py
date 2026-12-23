"""Repository Preflight orchestration: static scan, HITL provisioning, and baseline testing."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from uuid import UUID, uuid4

from app.api.action_approvals import ActionApprovalService
from app.core.config import (
    DEFAULT_PINNED_PYTHON_IMAGE,
    DependencyProvisioningSettings,
    ExecutionSettings,
)
from app.core.errors import RepositoryNotFoundError, RepositoryNotReadyError
from app.execution.command_selector import ALLOWED_TEST_COMMANDS, PythonTestCommandSelector
from app.execution.dependencies import PythonDependencyManifestParser
from app.execution.docker_runner import DockerTestRunner, TestRunner, sanitize_output
from app.execution.hybrid_provisioner import HybridDependencyProvisioner
from app.execution.models import DockerExecutionConfig, TestCommandSelection, TestExecutionResult
from app.execution.preflight_detector import scan_repository_environment
from app.ingestion.models import RepositoryRequest
from app.ingestion.service import RepositoryIngestionService
from app.models.preflight import RepositoryPreflightProfile, SqlitePreflightStore
from app.models.repository import SqliteRepositoryStore

_PYTEST_FAILED_RE = re.compile(r"^FAILED\s+(\S+)", re.MULTILINE)
_UNITTEST_FAIL_RE = re.compile(r"^(?:FAIL|ERROR):\s+([^\n(]+(?:\([^)]+\))?)", re.MULTILINE)
_APPROVAL_ID_RE = re.compile(r"approval_id=([0-9a-f-]{36})")


def parse_failing_test_ids(stdout: str, stderr: str) -> tuple[str, ...]:
    """Extract deterministic failing test identifiers from pytest or unittest output."""
    combined = "\n".join(part for part in (stdout, stderr) if part)
    found: list[str] = []
    for match in _PYTEST_FAILED_RE.finditer(combined):
        tid = match.group(1).strip()
        if tid and tid not in found:
            found.append(tid)
    for match in _UNITTEST_FAIL_RE.finditer(combined):
        tid = match.group(1).strip()
        if tid and tid not in found:
            found.append(tid)
    return tuple(found)


class RepositoryPreflightService:
    """Prepares a verified, reusable repository environment and baseline test record."""

    def __init__(
        self,
        *,
        repository_store: SqliteRepositoryStore,
        preflight_store: SqlitePreflightStore,
        ingestion_service: RepositoryIngestionService,
        action_approval_service: ActionApprovalService | None = None,
        hybrid_provisioner: HybridDependencyProvisioner | None = None,
        provisioning_settings: DependencyProvisioningSettings | None = None,
        execution_settings: ExecutionSettings | None = None,
        test_runner: TestRunner | None = None,
    ) -> None:
        self._repositories = repository_store
        self._preflights = preflight_store
        self._ingestion = ingestion_service
        self._action_approvals = action_approval_service
        self._prov_settings = provisioning_settings or DependencyProvisioningSettings()
        self._exec_settings = execution_settings or ExecutionSettings()
        self._hybrid = hybrid_provisioner or HybridDependencyProvisioner(
            settings=self._prov_settings,
            action_approval_service=action_approval_service,
        )
        self._runner = test_runner or DockerTestRunner()
        self._selector = PythonTestCommandSelector()
        self._dep_parser = PythonDependencyManifestParser()

    def get_preflight(
        self,
        repository_id: UUID,
        *,
        owner_user_id: str | None = None,
        include_legacy: bool = False,
    ) -> RepositoryPreflightProfile | None:
        repo = self._repositories.get_repository(
            repository_id,
            owner_user_id=owner_user_id,
            include_legacy=include_legacy,
        )
        if repo is None or repo.status == "deleting":
            raise RepositoryNotFoundError("repository not found")
        return self._preflights.get_profile(
            repository_id,
            owner_user_id=owner_user_id,
            include_legacy=include_legacy,
        )

    def run_preflight(
        self,
        repository_id: UUID,
        *,
        owner_user_id: str | None = None,
        include_legacy: bool = False,
        actor: str = "operator",
        selected_python_version: str | None = None,
        selected_project_root: str | None = None,
        selected_test_command_id: str | None = None,
        acknowledge_baseline_failures: bool = False,
    ) -> RepositoryPreflightProfile:
        repo = self._repositories.get_repository(
            repository_id,
            owner_user_id=owner_user_id,
            include_legacy=include_legacy,
        )
        if repo is None or repo.status == "deleting":
            raise RepositoryNotFoundError("repository not found")
        if not repo.current_commit_sha:
            raise RepositoryNotReadyError("repository must be indexed with a pinned commit before preflight")

        existing = self._preflights.get_profile(
            repository_id,
            owner_user_id=owner_user_id,
            include_legacy=include_legacy,
        )
        now = datetime.now(timezone.utc)
        eff_py = selected_python_version or (
            existing.selected_python_version if existing and existing.commit_sha == repo.current_commit_sha else None
        )
        eff_root = selected_project_root or (
            existing.project_root if existing and existing.commit_sha == repo.current_commit_sha else None
        )
        eff_cmd = selected_test_command_id or (
            existing.selected_test_command_id if existing and existing.commit_sha == repo.current_commit_sha else None
        )

        # Resume path: if already at baseline_failed for same commit and user acknowledges, mark ready without re-running!
        if (
            existing is not None
            and existing.commit_sha == repo.current_commit_sha
            and existing.status == "baseline_failed"
            and acknowledge_baseline_failures
        ):
            return self._preflights.save_profile(
                existing.model_copy(
                    update={
                        "baseline_acknowledged": True,
                        "baseline_acknowledged_by": actor,
                        "baseline_acknowledged_at": now,
                        "status": "ready",
                        "error_code": None,
                        "error_message": None,
                    }
                )
            )

        ingested = None
        leased_key: str | None = None
        try:
            if isinstance(self._ingestion, RepositoryIngestionService):
                ingested = self._ingestion.ingest(
                    RepositoryRequest(repository_url=repo.canonical_url, commit=repo.current_commit_sha),
                    owner_user_id=repo.owner_user_id,
                )
            else:
                ingested = self._ingestion.ingest(
                    RepositoryRequest(repository_url=repo.canonical_url, commit=repo.current_commit_sha)
                )

            scan = scan_repository_environment(
                ingested.workspace_path,
                preferred_project_root=eff_root,
                preferred_python_version=eff_py,
                preferred_test_command_id=eff_cmd,
            )

            pending_decisions: list[str] = []
            if scan.ambiguous_runtime:
                pending_decisions.append("select_python_version")
            if scan.ambiguous_project_root:
                pending_decisions.append("select_project_root")
            if scan.ambiguous_test_command:
                pending_decisions.append("select_test_command")

            resolved_py = eff_py or scan.detected_python_version or "3.12"
            base_profile = RepositoryPreflightProfile(
                preflight_id=existing.preflight_id if existing else uuid4(),
                repository_id=repository_id,
                owner_user_id=repo.owner_user_id if repo.owner_user_id is not None else owner_user_id,
                commit_sha=repo.current_commit_sha,
                detected_python_version=scan.detected_python_version,
                selected_python_version=resolved_py,
                docker_image=self._exec_settings.docker_image,
                project_root=scan.selected_project_root,
                candidate_project_roots=scan.project_roots,
                candidate_python_versions=scan.candidate_python_versions,
                manifests_found=scan.manifests_found,
                dependency_fingerprint=scan.dependency_fingerprint,
                selected_test_command_id=scan.selected_test_command_id,
                candidate_test_commands=scan.candidate_test_commands,
                status="pending_scan",
                pending_decisions=tuple(pending_decisions),
                created_at=existing.created_at if existing else now,
                updated_at=now,
            )

            if pending_decisions:
                return self._preflights.save_profile(
                    base_profile.model_copy(update={"status": "needs_user_input"})
                )

            # Check non-3.12 explicit runtime mismatch against configured Docker image
            if scan.detected_python_version and scan.detected_python_version != "3.12" and selected_python_version is None:
                return self._preflights.save_profile(
                    base_profile.model_copy(
                        update={
                            "status": "needs_user_input",
                            "pending_decisions": ("confirm_python_version",),
                            "error_code": "python_version_mismatch",
                            "error_message": (
                                f"Repository specifies Python {scan.detected_python_version}, "
                                f"while default container uses 3.12. Confirm runtime to proceed."
                            ),
                        }
                    )
                )

            target_ws = (
                ingested.workspace_path
                if scan.selected_project_root == "."
                else (ingested.workspace_path / scan.selected_project_root)
            )
            parsed_deps = self._dep_parser.parse(target_ws)

            env_path: Path | None = None
            env_cache_key: str | None = None
            wheel_snapshot: tuple[dict[str, object], ...] = ()
            if parsed_deps.has_external_dependencies:
                ctx_id = f"preflight-{repository_id}-{scan.dependency_fingerprint[:16]}"
                outcome = self._hybrid.provision(
                    parsed_deps,
                    repository_id=str(repository_id),
                    commit_sha=repo.current_commit_sha,
                    pin_lease=True,
                    execution_context_id=ctx_id,
                    action_approval_service=self._action_approvals,
                )
                prov_res = outcome.provisioning_result
                if outcome.resolution_record is not None:
                    wheel_snapshot = tuple(
                        item.model_dump(mode="json") for item in outcome.resolution_record.resolved_packages
                    )
                if prov_res.status in {"provisioned", "cache_hit"}:
                    env_path = prov_res.site_packages_path
                    env_cache_key = prov_res.cache_key
                    leased_key = prov_res.cache_key
                elif prov_res.status == "dependency_unavailable":
                    aid_matches = tuple(_APPROVAL_ID_RE.findall(prov_res.message))
                    if aid_matches:
                        return self._preflights.save_profile(
                            base_profile.model_copy(
                                update={
                                    "status": "provisioning",
                                    "resolved_wheel_snapshot": wheel_snapshot,
                                    "pending_action_approval_ids": aid_matches,
                                    "error_code": prov_res.error_code,
                                    "error_message": prov_res.message,
                                }
                            )
                        )
                    err_msg = prov_res.message
                    if prov_res.error_code == "network_provisioning_disabled":
                        err_msg = (
                            "Required dependencies are unavailable offline and network provisioning is disabled "
                            "(ALLOW_DEPENDENCY_NETWORK_PROVISIONING=false). Enable network provisioning in backend "
                            "configuration to request HITL dependency approval."
                        )
                    return self._preflights.save_profile(
                        base_profile.model_copy(
                            update={
                                "status": "failed",
                                "resolved_wheel_snapshot": wheel_snapshot,
                                "pending_action_approval_ids": (),
                                "error_code": prov_res.error_code or "dependency_unavailable",
                                "error_message": err_msg,
                            }
                        )
                    )
                else:
                    return self._preflights.save_profile(
                        base_profile.model_copy(
                            update={
                                "status": "failed",
                                "resolved_wheel_snapshot": wheel_snapshot,
                                "error_code": prov_res.error_code,
                                "error_message": prov_res.message,
                            }
                        )
                    )

            # Baseline tests (when test suite exists)
            cmd_id = scan.selected_test_command_id
            if cmd_id is None or cmd_id not in ALLOWED_TEST_COMMANDS:
                return self._preflights.save_profile(
                    base_profile.model_copy(
                        update={
                            "resolved_wheel_snapshot": wheel_snapshot,
                            "env_cache_key": env_cache_key,
                            "baseline_status": "no_tests",
                            "status": "ready",
                        }
                    )
                )

            exec_cfg = DockerExecutionConfig(
                image=self._exec_settings.docker_image or DEFAULT_PINNED_PYTHON_IMAGE,
                provisioned_env_path=env_path,
            )
            selection = TestCommandSelection(
                supported=True,
                command_id=cmd_id,
                command=ALLOWED_TEST_COMMANDS[cmd_id],
            )
            test_res: TestExecutionResult = self._runner.run(target_ws, selection, exec_cfg)
            out_excerpt, _ = sanitize_output(
                "\n".join(p for p in (test_res.stdout, test_res.stderr) if p),
                2048,
            )
            if test_res.status == "passed":
                return self._preflights.save_profile(
                    base_profile.model_copy(
                        update={
                            "resolved_wheel_snapshot": wheel_snapshot,
                            "env_cache_key": env_cache_key,
                            "baseline_status": "passed",
                            "baseline_failing_tests": (),
                            "baseline_stdout_excerpt": out_excerpt,
                            "status": "ready",
                        }
                    )
                )

            if test_res.failure_category in {"infrastructure_failure", "docker_unavailable", "resource_limit_exceeded"}:
                return self._preflights.save_profile(
                    base_profile.model_copy(
                        update={
                            "resolved_wheel_snapshot": wheel_snapshot,
                            "env_cache_key": env_cache_key,
                            "baseline_status": "infrastructure_error",
                            "baseline_stdout_excerpt": out_excerpt,
                            "status": "failed",
                            "error_code": test_res.failure_category,
                            "error_message": test_res.stderr or "Baseline Docker execution failed.",
                        }
                    )
                )

            failing_ids = parse_failing_test_ids(test_res.stdout, test_res.stderr)
            if acknowledge_baseline_failures:
                return self._preflights.save_profile(
                    base_profile.model_copy(
                        update={
                            "resolved_wheel_snapshot": wheel_snapshot,
                            "env_cache_key": env_cache_key,
                            "baseline_status": "failed",
                            "baseline_failing_tests": failing_ids,
                            "baseline_acknowledged": True,
                            "baseline_acknowledged_by": actor,
                            "baseline_acknowledged_at": now,
                            "baseline_stdout_excerpt": out_excerpt,
                            "status": "ready",
                        }
                    )
                )

            return self._preflights.save_profile(
                base_profile.model_copy(
                    update={
                        "resolved_wheel_snapshot": wheel_snapshot,
                        "env_cache_key": env_cache_key,
                        "baseline_status": "failed",
                        "baseline_failing_tests": failing_ids,
                        "baseline_acknowledged": False,
                        "baseline_stdout_excerpt": out_excerpt,
                        "status": "baseline_failed",
                        "error_code": "baseline_tests_failed",
                        "error_message": f"{len(failing_ids) or 1} baseline test(s) failed on clean base commit.",
                    }
                )
            )
        except Exception as error:
            safe_msg, _ = sanitize_output(str(error) or type(error).__name__, 300)
            failed_profile = RepositoryPreflightProfile(
                preflight_id=existing.preflight_id if existing else uuid4(),
                repository_id=repository_id,
                owner_user_id=repo.owner_user_id if repo.owner_user_id is not None else owner_user_id,
                commit_sha=repo.current_commit_sha,
                docker_image=self._exec_settings.docker_image,
                status="failed",
                error_code="preflight_failed",
                error_message=f"{type(error).__name__}: {safe_msg}",
                created_at=existing.created_at if existing else now,
                updated_at=now,
            )
            return self._preflights.save_profile(failed_profile)
        finally:
            if leased_key is not None:
                self._hybrid.release_lease(leased_key)
            if ingested is not None:
                try:
                    self._ingestion.cleanup(ingested)
                except Exception:
                    pass
