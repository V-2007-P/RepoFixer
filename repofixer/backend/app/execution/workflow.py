"""LangGraph execution, reflection, and bounded self-correction workflow."""

from __future__ import annotations

from hashlib import sha256
import logging
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from typing import TypedDict

logger = logging.getLogger(__name__)

from langgraph.graph import END, START, StateGraph  # type: ignore[import-not-found]

from app.agents.models import CandidatePatch, Evidence, FixPlan, IssueAnalysis, PlannedChange
from app.agents.patch_validator import is_approved_new_test_path, normalize_patch_hunk_counts, validate_patch
from app.agents.workflow import AgentModel
from app.core.config import (
    DEFAULT_PINNED_PYTHON_IMAGE,
    DependencyProvisioningSettings,
    ExecutionSettings,
)
from app.execution.command_selector import (
    ALLOWED_TEST_COMMANDS,
    CommandSelector,
    PythonTestCommandSelector,
    build_targeted_unittest_command,
)
from app.execution.dependencies import ParsedDependencyManifest, PythonDependencyManifestParser
from app.execution.docker_runner import DockerTestRunner, TestRunner, sanitize_output
from app.execution.models import (
    PERMANENT_FAILURE_CATEGORIES,
    AttemptRecord,
    DifferentialCheckResult,
    DockerExecutionConfig,
    ExecutionFailure,
    ExecutionRequest,
    ExecutionStatus,
    ExecutionWorkspace,
    FailureCategory,
    FinalExecutionReport,
    FrameworkDetectionResult,
    PatchApplicationResult,
    ReflectionFeedback,
    TestCommandSelection,
    TestExecutionResult,
    ValidationStrategy,
)
from app.execution.patch_applier import GitPatchApplier, PatchApplier
from app.execution.hybrid_provisioner import DependencyResolutionRecord, HybridDependencyProvisioner
from app.execution.provisioner import ProvisioningResult, PythonEnvironmentProvisioner
from app.execution.pytest_plugin_metadata import (
    extract_pytest_plugin_metadata,
    materialize_pytest_plugin_dist_info,
)
from app.execution.strategy import (
    AdaptiveValidationSelector,
    SplitPatchResult,
    StaticDocValidator,
    split_candidate_patch,
)
from app.execution.wheel_downloader import IsolatedWheelDownloader
from app.execution.wheel_verifier import VerifiedOfflineProvisioner
from app.execution.workspace import ExecutionWorkspaceManager
from app.ingestion.compatibility import CompatibilityReport


class ExecutionGraphState(TypedDict, total=False):
    repository_id: str
    expected_commit_sha: str
    source_workspace: Path
    issue_analysis: IssueAnalysis
    plan: FixPlan
    evidence: tuple[Evidence, ...]
    allowed_paths: tuple[str, ...]
    docker_config: DockerExecutionConfig
    attempt: int
    max_attempts: int
    current_patch: CandidatePatch
    current_patch_id: str
    workspace: ExecutionWorkspace | None
    patch_application: PatchApplicationResult | None
    framework_detection: FrameworkDetectionResult | None
    parsed_dependencies: ParsedDependencyManifest | None
    provisioning_result: ProvisioningResult | None
    resolution_record: DependencyResolutionRecord | None
    leased_cache_key: str | None
    provisioned_env_path: Path | None
    repo_metadata_path: Path | None
    include_src_pythonpath: bool
    _active_leases: list[str]
    _active_meta_dirs: list[Path]
    compatibility: CompatibilityReport | None
    auto_generate_regression_tests: bool
    baseline_failing_tests: tuple[str, ...]
    validation_strategy: ValidationStrategy | None
    split_patch: SplitPatchResult | None
    locked_test_diff: str | None
    differential_check: DifferentialCheckResult | None
    doc_validation_only: bool
    command_selection: TestCommandSelection | None
    test_result: TestExecutionResult | None
    failure: ExecutionFailure | None
    reflection: ReflectionFeedback | None
    attempts: tuple[AttemptRecord, ...]
    final_status: ExecutionStatus
    report: FinalExecutionReport


def _patch_id(patch: CandidatePatch) -> str:
    return sha256(patch.unified_diff.encode("utf-8", errors="replace")).hexdigest()[:12]


_INVALID_BASE_FAILURE_PATTERNS = (
    "syntaxerror:",
    "indentationerror:",
    "taberror:",
    "error collecting",
    "collected 0 items",
    "no tests ran",
    "ran 0 tests",
    "no module named 'pytest'",
    "no module named \"pytest\"",
    "usage: ",
)
_MODULE_NOT_FOUND_RE = re.compile(r"No module named ['\"]([A-Za-z0-9_.-]+)['\"]", re.IGNORECASE)


def _classify_base_failure(
    base_res: TestExecutionResult,
    production_paths: tuple[str, ...],
) -> tuple[bool, str]:
    """Return (reproduced_on_base, classification) ensuring infra/syntax/unrelated errors never count."""
    if base_res.status in {"docker_unavailable", "infrastructure_failure", "timeout", "resource_limit_exceeded"}:
        return False, "infrastructure_error"
    if base_res.status == "passed":
        return False, "not_reproduced"

    combined = f"{base_res.stdout}\n{base_res.stderr}"
    lowered = combined.lower()
    if any(pat in lowered for pat in _INVALID_BASE_FAILURE_PATTERNS):
        return False, "invalid_base_failure"

    # Check ModuleNotFoundError: allow only when the missing module is one of the newly added production modules.
    prod_modules: set[str] = set()
    for p in production_paths:
        pure = PurePosixPath(p)
        if pure.suffix == ".py":
            prod_modules.add(pure.stem)
            prod_modules.update(pure.parts[:-1])
    for m in _MODULE_NOT_FOUND_RE.finditer(combined):
        missing_mod = m.group(1).split(".", 1)[0]
        if missing_mod not in prod_modules:
            return False, "invalid_base_failure"

    return True, "reproduced"


class PatchExecutionWorkflow:
    """Bounded LangGraph pipeline: workspace -> apply -> detect -> parse -> provision -> finalize -> Docker -> reflect."""

    def __init__(
        self,
        *,
        model: AgentModel | None = None,
        workspace_manager: ExecutionWorkspaceManager | None = None,
        patch_applier: PatchApplier | None = None,
        command_selector: CommandSelector | None = None,
        dependency_parser: PythonDependencyManifestParser | None = None,
        provisioner: PythonEnvironmentProvisioner | None = None,
        hybrid_provisioner: HybridDependencyProvisioner | None = None,
        wheel_downloader: IsolatedWheelDownloader | None = None,
        verified_provisioner: VerifiedOfflineProvisioner | None = None,
        provisioning_settings: DependencyProvisioningSettings | None = None,
        runner: TestRunner | None = None,
        settings: ExecutionSettings | None = None,
        docker_config: DockerExecutionConfig | None = None,
    ) -> None:
        self._model = model
        self._settings = settings or ExecutionSettings()
        self._workspace_manager = workspace_manager or ExecutionWorkspaceManager(self._settings)
        self._patch_applier = patch_applier or GitPatchApplier()
        self._command_selector = command_selector or PythonTestCommandSelector()
        self._dependency_parser = dependency_parser or PythonDependencyManifestParser()
        self._strategy_selector = AdaptiveValidationSelector()
        self._doc_validator = StaticDocValidator()
        self._runner = runner or DockerTestRunner()
        self._docker_config = docker_config or DockerExecutionConfig(
            image=self._settings.docker_image,
            cpus=self._settings.cpus,
            memory_mb=self._settings.memory_mb,
            pids_limit=self._settings.pids_limit,
            timeout_seconds=self._settings.timeout_seconds,
            tmpfs_size_mb=self._settings.tmpfs_size_mb,
            max_output_bytes=self._settings.max_output_bytes,
        )
        effective_prov_settings = provisioning_settings or (
            provisioner._settings
            if provisioner is not None
            else DependencyProvisioningSettings(
                builder_image=self._docker_config.image,
                trusted_wheelhouse_path=self._docker_config.trusted_wheelhouse_path,
            )
        )
        self._provisioner = provisioner or PythonEnvironmentProvisioner(
            settings=effective_prov_settings.model_copy(update={"allow_network_provisioning": False})
        )
        self._hybrid_provisioner = hybrid_provisioner or HybridDependencyProvisioner(
            settings=effective_prov_settings,
            offline_provisioner=self._provisioner,
            wheel_downloader=wheel_downloader,
            verified_provisioner=verified_provisioner,
        )

        graph = StateGraph(ExecutionGraphState)
        graph.add_node("prepare_workspace", self._prepare_workspace)
        graph.add_node("apply_patch", self._apply_patch)
        graph.add_node("detect_framework", self._detect_framework)
        graph.add_node("select_strategy", self._select_strategy)
        graph.add_node("parse_dependencies", self._parse_dependencies)
        graph.add_node("provision_dependencies", self._provision_dependencies)
        graph.add_node("finalize_command", self._finalize_command)
        graph.add_node("run_tests", self._run_tests)
        graph.add_node("analyze_result", self._analyze_result)
        graph.add_node("reflection", self._reflection)
        graph.add_node("build_report", self._build_report)

        graph.add_edge(START, "prepare_workspace")
        graph.add_conditional_edges(
            "prepare_workspace",
            self._continue_if_no_failure,
            {"continue": "apply_patch", "stop": "analyze_result"},
        )
        graph.add_conditional_edges(
            "apply_patch",
            self._continue_if_no_failure,
            {"continue": "detect_framework", "stop": "analyze_result"},
        )
        graph.add_conditional_edges(
            "detect_framework",
            self._continue_if_no_failure,
            {"continue": "select_strategy", "stop": "analyze_result"},
        )
        graph.add_conditional_edges(
            "select_strategy",
            self._route_after_strategy,
            {"continue": "parse_dependencies", "doc_done": "analyze_result", "stop": "analyze_result"},
        )
        graph.add_conditional_edges(
            "parse_dependencies",
            self._continue_if_no_failure,
            {"continue": "provision_dependencies", "stop": "analyze_result"},
        )
        graph.add_conditional_edges(
            "provision_dependencies",
            self._continue_if_no_failure,
            {"continue": "finalize_command", "stop": "analyze_result"},
        )
        graph.add_conditional_edges(
            "finalize_command",
            self._continue_if_no_failure,
            {"continue": "run_tests", "stop": "analyze_result"},
        )
        graph.add_edge("run_tests", "analyze_result")
        graph.add_conditional_edges(
            "analyze_result",
            self._route_after_analysis,
            {"success": "build_report", "retry": "reflection", "stop": "build_report"},
        )
        graph.add_conditional_edges(
            "reflection",
            self._continue_if_no_failure,
            {"continue": "prepare_workspace", "stop": "build_report"},
        )
        graph.add_edge("build_report", END)
        self._graph = graph.compile()

    def run(
        self,
        *,
        repository_id: str,
        expected_commit_sha: str,
        source_workspace: Path,
        patch: CandidatePatch,
        plan: FixPlan,
        issue_analysis: IssueAnalysis,
        evidence: tuple[Evidence, ...],
        patch_id: str | None = None,
        compatibility: CompatibilityReport | None = None,
        auto_generate_regression_tests: bool = False,
        baseline_failing_tests: tuple[str, ...] = (),
    ) -> FinalExecutionReport:
        allowed_paths = tuple(dict.fromkeys(change.path for change in plan.changes))
        resolved_patch_id = patch_id or _patch_id(patch)
        validated = ExecutionRequest(
            repository_id=repository_id,
            expected_commit_sha=expected_commit_sha,
            source_workspace=source_workspace,
            patch=patch,
            allowed_paths=allowed_paths,
            patch_id=resolved_patch_id,
            attempt=1,
        )
        active_leases: list[str] = []
        active_meta_dirs: list[Path] = []
        initial: ExecutionGraphState = {
            "repository_id": validated.repository_id,
            "expected_commit_sha": validated.expected_commit_sha,
            "source_workspace": validated.source_workspace,
            "issue_analysis": issue_analysis,
            "plan": plan,
            "evidence": evidence,
            "compatibility": compatibility,
            "auto_generate_regression_tests": auto_generate_regression_tests,
            "baseline_failing_tests": baseline_failing_tests,
            "allowed_paths": validated.allowed_paths,
            "docker_config": self._docker_config,
            "attempt": validated.attempt,
            "max_attempts": 3,
            "current_patch": validated.patch,
            "current_patch_id": validated.patch_id,
            "attempts": (),
            "_active_leases": active_leases,
            "_active_meta_dirs": active_meta_dirs,
        }
        try:
            final_state = self._graph.invoke(initial)
            return final_state["report"]
        finally:
            while active_leases:
                self._hybrid_provisioner.release_lease(active_leases.pop())
            while active_meta_dirs:
                shutil.rmtree(active_meta_dirs.pop(), ignore_errors=True)

    def _prepare_workspace(self, state: ExecutionGraphState) -> ExecutionGraphState:
        patch = state["current_patch"]
        allowed = set(state["allowed_paths"])
        allowed_new_tests = {
            change.path for change in state["plan"].changes if change.change_type == "create_test"
        }
        allowed_new_sources = {
            change.path for change in state["plan"].changes if change.change_type == "create_file"
        }
        validation = validate_patch(
            patch.unified_diff,
            allowed,
            allowed_new_test_paths=allowed_new_tests,
            allowed_new_source_paths=allowed_new_sources,
        )
        if not validation.valid:
            return {
                "workspace": None,
                "patch_application": PatchApplicationResult(
                    applied=False,
                    changed_paths=validation.changed_paths,
                    error="; ".join(validation.errors),
                ),
                "framework_detection": None,
                "parsed_dependencies": None,
                "provisioning_result": None,
                "leased_cache_key": None,
                "provisioned_env_path": None,
                "command_selection": None,
                "test_result": None,
                "failure": ExecutionFailure(
                    category="patch_validation_failed",
                    message="; ".join(validation.errors),
                    retryable=False,
                ),
            }

        try:
            workspace = self._workspace_manager.prepare(
                source_workspace=state["source_workspace"],
                repository_id=state["repository_id"],
                expected_commit_sha=state["expected_commit_sha"],
                attempt=state["attempt"],
            )
            return {
                "workspace": workspace,
                "patch_application": None,
                "framework_detection": None,
                "parsed_dependencies": None,
                "provisioning_result": None,
                "leased_cache_key": None,
                "provisioned_env_path": None,
                "command_selection": None,
                "test_result": None,
                "failure": None,
            }
        except Exception as error:
            return {
                "workspace": None,
                "patch_application": None,
                "framework_detection": None,
                "parsed_dependencies": None,
                "provisioning_result": None,
                "leased_cache_key": None,
                "provisioned_env_path": None,
                "command_selection": None,
                "test_result": None,
                "failure": ExecutionFailure(
                    category="workspace_error",
                    message=str(error) or "failed to prepare isolated execution workspace",
                    retryable=False,
                ),
            }

    def _apply_patch(self, state: ExecutionGraphState) -> ExecutionGraphState:
        workspace = state.get("workspace")
        if workspace is None:
            return {
                "failure": ExecutionFailure(
                    category="workspace_error",
                    message="isolated workspace is missing",
                    retryable=False,
                )
            }
        try:
            result = self._patch_applier.apply(
                workspace,
                state["current_patch"],
                set(state["allowed_paths"]),
            )
        except Exception as error:
            return {
                "patch_application": PatchApplicationResult(applied=False, error=str(error)),
                "failure": ExecutionFailure(
                    category="patch_application_failed",
                    message="patch application raised an unexpected error",
                    retryable=False,
                ),
            }
        if not result.applied:
            return {
                "patch_application": result,
                "failure": ExecutionFailure(
                    category="patch_application_failed",
                    message=result.error or "patch application failed",
                    retryable=False,
                ),
            }
        return {"patch_application": result, "failure": None}

    def _detect_framework(self, state: ExecutionGraphState) -> ExecutionGraphState:
        workspace = state.get("workspace")
        if workspace is None:
            return {
                "failure": ExecutionFailure(
                    category="workspace_error",
                    message="isolated workspace is missing",
                    retryable=False,
                )
            }
        if hasattr(self._command_selector, "detect_framework"):
            detection = self._command_selector.detect_framework(workspace.workspace_path)
        else:
            legacy = self._command_selector.select(workspace.workspace_path, state["docker_config"])
            if not legacy.supported:
                category: FailureCategory = (
                    "dependency_unavailable"
                    if legacy.failure_category == "dependency_unavailable"
                    else "unsupported_repository"
                )
                return {
                    "command_selection": legacy,
                    "failure": ExecutionFailure(
                        category=category,
                        message=legacy.reason or "repository test command is unsupported",
                        retryable=False,
                    ),
                }
            detection = FrameworkDetectionResult(
                supported=True,
                framework="pytest" if legacy.command_id == "pytest" else "unittest",
                command_id=legacy.command_id,
                requires_pytest=legacy.command_id == "pytest",
            )
        if not detection.supported:
            # Defer unsupported classification to _select_strategy so adaptive modes
            # (doc_static_validation, python_compile_smoke, differential_regression) can run.
            return {"framework_detection": detection, "failure": None}
        return {"framework_detection": detection, "failure": None}

    def _select_strategy(self, state: ExecutionGraphState) -> ExecutionGraphState:
        workspace = state.get("workspace")
        framework = state.get("framework_detection")
        if workspace is None or framework is None:
            return {
                "failure": ExecutionFailure(
                    category="workspace_error",
                    message="workspace or framework state is missing",
                    retryable=False,
                )
            }

        patch_app = state.get("patch_application")
        changed_paths = patch_app.changed_paths if patch_app is not None and patch_app.changed_paths else state["allowed_paths"]
        try:
            parsed_preview = self._dependency_parser.parse(workspace.workspace_path)
        except Exception:
            parsed_preview = None

        strategy = self._strategy_selector.select(
            issue_analysis=state["issue_analysis"],
            plan=state["plan"],
            patch=state["current_patch"],
            compatibility=state.get("compatibility"),
            changed_paths=changed_paths,
            framework=framework,
            parsed_dependencies=parsed_preview,
            docker_config=state["docker_config"],
        )

        # Documentation-only validation (validate against clean source_workspace before _apply_patch)
        if strategy.strategy == "doc_static_validation":
            doc_res = self._doc_validator.validate(state["source_workspace"], state["current_patch"].unified_diff)
            if not doc_res.valid:
                return {
                    "validation_strategy": strategy,
                    "doc_validation_only": True,
                    "failure": ExecutionFailure(
                        category="patch_validation_failed",
                        message="; ".join(doc_res.errors),
                        retryable=False,
                    ),
                }
            if not strategy.run_existing_tests:
                return {
                    "validation_strategy": strategy,
                    "doc_validation_only": True,
                    "command_selection": TestCommandSelection(
                        supported=True,
                        command_id="doc_static_validation",
                        command=(),
                    ),
                    "test_result": TestExecutionResult(
                        status="passed",
                        exit_code=0,
                        stdout="doc_static_validation passed (git apply --check, Markdown fences, local references); no repository test suite executed.",
                        stderr="",
                        duration_seconds=0.0,
                        container_cleaned=True,
                        failure_category="none",
                    ),
                    "failure": None,
                }
            return {"validation_strategy": strategy, "doc_validation_only": False, "failure": None}

        # Differential regression: split production vs generated_test_diff
        if strategy.strategy == "differential_regression":
            try:
                split = split_candidate_patch(state["current_patch"].unified_diff)
            except ValueError as error:
                return {
                    "validation_strategy": strategy,
                    "failure": ExecutionFailure(
                        category="patch_validation_failed",
                        message=str(error),
                        retryable=False,
                    ),
                }
            if not split.generated_test_diff:
                should_generate = (
                    self._model is not None
                    and bool(state.get("auto_generate_regression_tests", False))
                )
                if should_generate:
                    return self._generate_regression_test(state=state, strategy=strategy, split=split)
                if not strategy.run_existing_tests:
                    return {
                        "validation_strategy": strategy,
                        "split_patch": split,
                        "failure": ExecutionFailure(
                            category="unsupported_repository",
                            message="Targeted regression test generation is required for differential validation (no tests/ patch included).",
                            retryable=False,
                            error_code="targeted_test_generation_required",
                        ),
                    }
                # Repository already has existing tests; run existing suite without fabricating differential proof.
                return {
                    "validation_strategy": strategy,
                    "split_patch": split,
                    "doc_validation_only": False,
                    "failure": None,
                }

            locked = state.get("locked_test_diff") or split.generated_test_diff
            return {
                "validation_strategy": strategy,
                "split_patch": split,
                "locked_test_diff": locked,
                "doc_validation_only": False,
                "failure": None,
            }

        return {"validation_strategy": strategy, "doc_validation_only": False, "failure": None}

    @staticmethod
    def _has_tautological_assertions(diff_text: str) -> bool:
        added_lines = [
            line[1:].strip()
            for line in diff_text.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
        for line in added_lines:
            compact = line.replace(" ", "")
            if compact in {"assertTrue", "assertTrue()", "self.assertTrue(True)", "assert1==1", "self.assertEqual(1,1)"}:
                return True
        return False

    def _generate_regression_test(
        self,
        *,
        state: ExecutionGraphState,
        strategy: ValidationStrategy,
        split: SplitPatchResult,
    ) -> ExecutionGraphState:
        assert self._model is not None
        workspace = state["workspace"]
        assert workspace is not None

        runner_pref = strategy.preferred_test_runner if strategy.preferred_test_runner in {"pytest", "unittest"} else "unittest"
        test_plan = FixPlan(
            proposed_change=f"Add grounded {runner_pref} regression test under tests/ for: {state['issue_analysis'].summary}",
            changes=(
                PlannedChange(
                    path="tests/test_regression.py",
                    change_type="create_test",
                    symbol_name="test_regression",
                    reason="Verify issue behavior and edge cases without modifying production code.",
                ),
            ),
        )
        feedback: list[str] = [
            f"preferred_test_runner={runner_pref}",
            f"production_diff={split.production_diff}",
            "constraint=Generate ONLY new test file(s) under tests/ (e.g. tests/test_regression.py). Do NOT modify production code.",
            "constraint=Assert actual issue behavior and edge cases; never write tautological assertions like assert True.",
        ]
        last_error = "regression test generation failed"
        max_gen_attempts = max(1, state.get("max_attempts", 3))
        for _ in range(max_gen_attempts):
            try:
                gen_patch = self._model.generate_patch(
                    state["issue_analysis"],
                    test_plan,
                    state["evidence"],
                    tuple(feedback),
                )
            except Exception as error:
                last_error = str(error) or "regression test generation raised an error"
                feedback.append(f"error={last_error}")
                continue

            gen_patch = CandidatePatch(
                unified_diff=normalize_patch_hunk_counts(gen_patch.unified_diff),
                rationale=gen_patch.rationale,
            )
            if self._has_tautological_assertions(gen_patch.unified_diff):
                last_error = "Generated regression test contains tautological assertions."
                feedback.append(f"error={last_error}")
                continue

            try:
                gen_split = split_candidate_patch(gen_patch.unified_diff)
            except ValueError as error:
                last_error = f"Generated test patch failed split validation: {error}"
                feedback.append(f"error={last_error}")
                continue

            if gen_split.production_diff or not gen_split.generated_test_diff:
                last_error = "Generated regression test must only add/modify approved files under tests/."
                feedback.append(f"error={last_error}")
                continue

            if not all(is_approved_new_test_path(p) for p in gen_split.test_paths):
                last_error = "Generated regression test path is outside approved tests/ allowlist."
                feedback.append(f"error={last_error}")
                continue

            validation = validate_patch(
                gen_split.generated_test_diff,
                set(gen_split.test_paths),
                allowed_new_test_paths=set(gen_split.test_paths),
            )
            if not validation.valid:
                last_error = "; ".join(validation.errors)
                feedback.append(f"error={last_error}")
                continue

            test_app = self._patch_applier.apply(
                workspace,
                CandidatePatch(unified_diff=gen_split.generated_test_diff, rationale="apply generated regression test"),
                set(gen_split.test_paths),
            )
            if not test_app.applied:
                last_error = test_app.error or "Failed to apply generated regression test to workspace."
                feedback.append(f"error={last_error}")
                continue

            combined_diff = state["current_patch"].unified_diff + gen_split.generated_test_diff
            combined_patch = CandidatePatch(
                unified_diff=combined_diff,
                rationale=state["current_patch"].rationale or gen_patch.rationale,
            )
            updated_changes = (
                *state["plan"].changes,
                *(
                    PlannedChange(
                        path=p,
                        change_type="create_test",
                        symbol_name="test_regression",
                        reason="auto-generated regression test",
                    )
                    for p in gen_split.test_paths
                ),
            )
            updated_plan = state["plan"].model_copy(update={"changes": updated_changes})
            updated_allowed = tuple(dict.fromkeys([*state["allowed_paths"], *gen_split.test_paths]))
            updated_split = split_candidate_patch(combined_diff)
            updated_framework = (
                self._command_selector.detect_framework(workspace.workspace_path)
                if hasattr(self._command_selector, "detect_framework")
                else state.get("framework_detection")
            )
            return {
                "current_patch": combined_patch,
                "current_patch_id": _patch_id(combined_patch),
                "plan": updated_plan,
                "allowed_paths": updated_allowed,
                "framework_detection": updated_framework,
                "validation_strategy": strategy.model_copy(update={"requires_targeted_test_generation": False}),
                "split_patch": updated_split,
                "locked_test_diff": gen_split.generated_test_diff,
                "doc_validation_only": False,
                "failure": None,
            }

        return {
            "validation_strategy": strategy,
            "split_patch": split,
            "failure": ExecutionFailure(
                category="patch_validation_failed",
                message=last_error,
                retryable=False,
                error_code="test_generation_invalid",
            ),
        }

    @staticmethod
    def _route_after_strategy(state: ExecutionGraphState) -> str:
        if state.get("failure") is not None:
            return "stop"
        if state.get("doc_validation_only"):
            return "doc_done"
        return "continue"

    def _parse_dependencies(self, state: ExecutionGraphState) -> ExecutionGraphState:
        workspace = state.get("workspace")
        if workspace is None:
            return {
                "failure": ExecutionFailure(
                    category="workspace_error",
                    message="isolated workspace is missing",
                    retryable=False,
                )
            }
        try:
            parsed = self._dependency_parser.parse(workspace.workspace_path)
        except Exception as error:
            return {
                "failure": ExecutionFailure(
                    category="unsupported_repository",
                    message=str(error) or "failed to parse dependency manifests",
                    retryable=False,
                )
            }
        if parsed.conflicts:
            return {
                "parsed_dependencies": parsed,
                "failure": ExecutionFailure(
                    category="unsupported_repository",
                    message=parsed.conflicts[0].message,
                    retryable=False,
                    error_code="dependency_conflict",
                ),
            }
        if parsed.unsupported_diagnostics:
            is_malformed = any(d.code == "malformed_manifest" for d in parsed.unsupported_diagnostics)
            return {
                "parsed_dependencies": parsed,
                "failure": ExecutionFailure(
                    category="unsupported_repository",
                    message=parsed.unsupported_diagnostics[0].message,
                    retryable=False,
                    error_code="invalid_manifest" if is_malformed else "unsupported_dependency",
                ),
            }
        if not parsed.is_provisionable:
            return {
                "parsed_dependencies": parsed,
                "failure": ExecutionFailure(
                    category="unsupported_repository",
                    message="dependency manifest is not provisionable",
                    retryable=False,
                    error_code="invalid_manifest",
                ),
            }
        return {"parsed_dependencies": parsed, "failure": None}

    def _provision_dependencies(self, state: ExecutionGraphState) -> ExecutionGraphState:
        framework = state.get("framework_detection")
        parsed = state.get("parsed_dependencies")
        if framework is None or parsed is None:
            return {
                "failure": ExecutionFailure(
                    category="infrastructure_failure",
                    message="framework detection or dependency parsing state is missing",
                    retryable=False,
                )
            }

        # Standard-library unittest fast path: no external dependencies required.
        if not parsed.has_external_dependencies:
            return {
                "provisioning_result": None,
                "resolution_record": None,
                "leased_cache_key": None,
                "provisioned_env_path": None,
                "failure": None,
            }
        # Custom pytest-enabled execution images already bundle pytest; skip external provisioning when
        # AST inference only detected `pytest` in tests/ without any other external dependencies.
        if (
            parsed.inferred_dependencies_used
            and not parsed.runtime_deps
            and [d.normalized_name for d in parsed.test_deps] == ["pytest"]
            and state["docker_config"].image != DEFAULT_PINNED_PYTHON_IMAGE
        ):
            return {
                "parsed_dependencies": parsed.model_copy(
                    update={
                        "test_deps": (),
                        "resolved_requirements": (),
                        "has_external_dependencies": False,
                    }
                ),
                "provisioning_result": None,
                "resolution_record": None,
                "leased_cache_key": None,
                "provisioned_env_path": None,
                "failure": None,
            }

        try:
            hybrid_outcome = self._hybrid_provisioner.provision(
                parsed,
                repository_id=state["repository_id"],
                commit_sha=state["expected_commit_sha"],
                pin_lease=True,
            )
            prov_result = hybrid_outcome.provisioning_result
            resolution_record = hybrid_outcome.resolution_record
        except Exception as error:
            return {
                "failure": ExecutionFailure(
                    category="infrastructure_failure",
                    message=str(error) or "dependency provisioning failed",
                    retryable=False,
                    error_code="provisioning_failed",
                )
            }

        if prov_result.status in {"provisioned", "cache_hit"}:
            if prov_result.cache_key is not None:
                state["_active_leases"].append(prov_result.cache_key)
            return {
                "provisioning_result": prov_result,
                "resolution_record": resolution_record,
                "leased_cache_key": prov_result.cache_key,
                "provisioned_env_path": prov_result.site_packages_path,
                "failure": None,
            }

        if prov_result.status == "dependency_unavailable":
            category: FailureCategory = "dependency_unavailable"
        elif prov_result.status in {"dependency_conflict", "unsupported_dependency", "invalid_manifest"}:
            category = "unsupported_repository"
        elif prov_result.status == "provisioning_timeout":
            category = "timeout"
        elif prov_result.error_code in {
            "wheel_hash_mismatch",
            "wheel_metadata_invalid",
            "wheel_incompatible",
            "wheel_archive_unsafe",
            "wheel_size_limit_exceeded",
            "wheel_verification_failed",
            "offline_install_failed",
        }:
            category = "dependency_unavailable"
        else:
            category = "infrastructure_failure"

        return {
            "provisioning_result": prov_result,
            "resolution_record": resolution_record,
            "leased_cache_key": None,
            "provisioned_env_path": None,
            "failure": ExecutionFailure(
                category=category,
                message=prov_result.message or f"dependency provisioning ended with {prov_result.status}",
                retryable=False,
                error_code=prov_result.error_code if prov_result.error_code != "none" else None,
            ),
        }

    def _finalize_command(self, state: ExecutionGraphState) -> ExecutionGraphState:
        workspace = state.get("workspace")
        framework = state.get("framework_detection")
        parsed = state.get("parsed_dependencies")
        if workspace is None or framework is None or parsed is None:
            return {
                "failure": ExecutionFailure(
                    category="workspace_error",
                    message="workspace or framework state is missing",
                    retryable=False,
                )
            }

        strategy = state.get("validation_strategy")
        if strategy is not None and strategy.strategy == "python_compile_smoke" and not framework.supported:
            selection = TestCommandSelection(
                supported=True,
                command_id="python_compile_smoke",
                command=ALLOWED_TEST_COMMANDS["python_compile_smoke"],
            )
            return {
                "command_selection": selection,
                "repo_metadata_path": None,
                "include_src_pythonpath": False,
                "failure": None,
            }

        if hasattr(self._command_selector, "finalize_selection"):
            selection = self._command_selector.finalize_selection(
                framework,
                state["docker_config"],
                provisioned_env_path=state.get("provisioned_env_path"),
                has_external_dependencies=parsed.has_external_dependencies,
            )
        else:
            selection = self._command_selector.select(workspace.workspace_path, state["docker_config"])

        if not selection.supported:
            category: FailureCategory = (
                "dependency_unavailable"
                if selection.failure_category == "dependency_unavailable"
                else "unsupported_repository"
            )
            return {
                "command_selection": selection,
                "failure": ExecutionFailure(
                    category=category,
                    message=selection.reason or "repository test command is unsupported",
                    retryable=False,
                ),
            }
        repo_metadata_path: Path | None = None
        include_src_pythonpath = False
        if framework.requires_pytest:
            plugin_meta = extract_pytest_plugin_metadata(workspace.workspace_path)
            if plugin_meta is not None:
                meta_root = self._settings.workspace_root
                meta_root.mkdir(parents=True, exist_ok=True)
                repo_metadata_path = Path(
                    tempfile.mkdtemp(prefix="repofixer-plugin-meta-", dir=meta_root)
                )
                materialize_pytest_plugin_dist_info(plugin_meta, repo_metadata_path)
                include_src_pythonpath = plugin_meta.needs_src_pythonpath
                state["_active_meta_dirs"].append(repo_metadata_path)

        return {
            "command_selection": selection,
            "repo_metadata_path": repo_metadata_path,
            "include_src_pythonpath": include_src_pythonpath,
            "failure": None,
        }

    def _run_tests(self, state: ExecutionGraphState) -> ExecutionGraphState:
        workspace = state["workspace"]
        selection = state["command_selection"]
        assert workspace is not None and selection is not None
        provisioned_env_path = state.get("provisioned_env_path")
        repo_metadata_path = state.get("repo_metadata_path")
        include_src_pythonpath = bool(state.get("include_src_pythonpath", False))
        exec_config = state["docker_config"]
        updates: dict[str, object] = {}
        if provisioned_env_path is not None:
            updates["provisioned_env_path"] = provisioned_env_path
        if repo_metadata_path is not None:
            updates["repo_metadata_path"] = repo_metadata_path
        if include_src_pythonpath:
            updates["include_src_pythonpath"] = True
        if updates:
            exec_config = DockerExecutionConfig(**{**exec_config.model_dump(), **updates})

        strategy = state.get("validation_strategy")
        split = state.get("split_patch")
        framework = state.get("framework_detection")
        if (
            strategy is not None
            and strategy.strategy == "differential_regression"
            and split is not None
            and split.generated_test_diff
        ):
            return self._run_differential_tests(
                state=state,
                workspace=workspace,
                selection=selection,
                exec_config=exec_config,
                strategy=strategy,
                split=split,
                framework=framework,
            )

        try:
            result = self._runner.run(workspace.workspace_path, selection, exec_config)
        except Exception as error:
            return {
                "test_result": TestExecutionResult(
                    status="infrastructure_failure",
                    stderr=str(error) or "docker runner failed",
                    duration_seconds=0.0,
                    container_cleaned=True,
                    failure_category="infrastructure_failure",
                ),
                "failure": ExecutionFailure(
                    category="infrastructure_failure",
                    message="test execution infrastructure failed",
                    retryable=False,
                ),
            }

        if result.status == "passed":
            return {"test_result": result, "failure": None}

        baseline_failing = state.get("baseline_failing_tests", ())
        if baseline_failing and result.status == "failed" and result.failure_category in {"none", "test_failure"}:
            from app.execution.preflight_service import parse_failing_test_ids

            actual_failing = parse_failing_test_ids(result.stdout, result.stderr)
            if actual_failing and set(actual_failing).issubset(set(baseline_failing)):
                adjusted = result.model_copy(
                    update={
                        "status": "passed",
                        "exit_code": 0,
                        "failure_category": "none",
                        "stdout": (
                            result.stdout.rstrip()
                            + "\n[baseline-delta] Only pre-existing acknowledged baseline failures occurred; no new regressions.\n"
                        ),
                    }
                )
                return {"test_result": adjusted, "failure": None}

        category = result.failure_category
        if category == "none":
            category = "test_failure"
        retryable = category in {"test_failure", "timeout"}
        return {
            "test_result": result,
            "failure": ExecutionFailure(
                category=category,
                message=result.stderr or f"execution ended with status {result.status}",
                retryable=retryable,
            ),
        }

    def _run_differential_tests(
        self,
        *,
        state: ExecutionGraphState,
        workspace: ExecutionWorkspace,
        selection: TestCommandSelection,
        exec_config: DockerExecutionConfig,
        strategy: ValidationStrategy,
        split: SplitPatchResult,
        framework: FrameworkDetectionResult | None,
    ) -> ExecutionGraphState:
        prod_sha = sha256(split.production_diff.encode("utf-8", errors="replace")).hexdigest()
        test_sha = sha256(split.generated_test_diff.encode("utf-8", errors="replace")).hexdigest()
        base_commit = state["expected_commit_sha"]

        target_selection = selection
        if framework is not None and framework.framework == "unittest" and len(split.test_paths) == 1:
            target_cmd = build_targeted_unittest_command(split.test_paths[0])
            target_selection = TestCommandSelection(
                supported=True,
                command_id="python_unittest_targeted",
                command=target_cmd,
            )

        base_ws: ExecutionWorkspace | None = None
        base_res: TestExecutionResult | None = None
        try:
            base_ws = self._workspace_manager.prepare(
                source_workspace=state["source_workspace"],
                repository_id=state["repository_id"],
                expected_commit_sha=base_commit,
                attempt=state["attempt"],
            )
            base_app = self._patch_applier.apply(
                base_ws,
                CandidatePatch(unified_diff=split.generated_test_diff, rationale="differential base test check"),
                set(split.test_paths),
            )
            if not base_app.applied:
                diff_rec = DifferentialCheckResult(
                    base_status="error",
                    patched_status="not_run",
                    reproduced_on_base=False,
                    passed_on_patched=False,
                    production_patch_sha256=prod_sha,
                    test_patch_sha256=test_sha,
                    base_commit_sha=base_commit,
                    expected_failure_classification="invalid_base_failure",
                    generated_test_paths=split.test_paths,
                    summary=base_app.error or "Failed to apply generated test patch to base commit.",
                )
                return {
                    "differential_check": diff_rec,
                    "failure": ExecutionFailure(
                        category="patch_application_failed",
                        message=diff_rec.summary,
                        retryable=False,
                    ),
                }
            base_res = self._runner.run(base_ws.workspace_path, target_selection, exec_config)
        except Exception as error:
            diff_rec = DifferentialCheckResult(
                base_status="error",
                patched_status="not_run",
                reproduced_on_base=False,
                passed_on_patched=False,
                production_patch_sha256=prod_sha,
                test_patch_sha256=test_sha,
                base_commit_sha=base_commit,
                expected_failure_classification="infrastructure_error",
                generated_test_paths=split.test_paths,
                summary=str(error) or "Base differential execution failed.",
            )
            return {
                "differential_check": diff_rec,
                "failure": ExecutionFailure(
                    category="infrastructure_failure",
                    message=diff_rec.summary,
                    retryable=False,
                ),
            }
        finally:
            if base_ws is not None:
                self._workspace_manager.cleanup_safely(base_ws)

        assert base_res is not None
        reproduced, classification = _classify_base_failure(base_res, split.production_paths)
        base_out, _ = sanitize_output(base_res.stdout, 2048)
        base_err, _ = sanitize_output(base_res.stderr, 2048)

        if not reproduced:
            base_status_mapped = (
                "passed"
                if base_res.status == "passed"
                else ("error" if classification == "infrastructure_error" else "failed")
            )
            diff_rec = DifferentialCheckResult(
                base_status=base_status_mapped,  # type: ignore[arg-type]
                base_exit_code=base_res.exit_code,
                patched_status="not_run",
                reproduced_on_base=False,
                passed_on_patched=False,
                production_patch_sha256=prod_sha,
                test_patch_sha256=test_sha,
                base_commit_sha=base_commit,
                expected_failure_classification=classification,  # type: ignore[arg-type]
                base_stdout_excerpt=base_out,
                base_stderr_excerpt=base_err,
                generated_test_paths=split.test_paths,
                summary=(
                    "Generated regression test passed on base commit and did not reproduce the issue."
                    if classification == "not_reproduced"
                    else f"Base test failure classified as {classification}; cannot prove bug reproduction."
                ),
            )
            fail_cat: FailureCategory = (
                base_res.failure_category
                if classification == "infrastructure_error" and base_res.failure_category != "none"
                else "test_failure"
            )
            return {
                "test_result": base_res,
                "differential_check": diff_rec,
                "failure": ExecutionFailure(
                    category=fail_cat,
                    message=diff_rec.summary,
                    retryable=False,
                    error_code=(
                        "test_generation_invalid"
                        if classification in {"not_reproduced", "invalid_base_failure"}
                        else None
                    ),
                ),
            }

        # Execute the same targeted test on the patched workspace.
        try:
            patched_res = self._runner.run(workspace.workspace_path, target_selection, exec_config)
            if (
                patched_res.status == "passed"
                and strategy.run_existing_tests
                and target_selection.command != selection.command
            ):
                full_res = self._runner.run(workspace.workspace_path, selection, exec_config)
                if full_res.status != "passed":
                    baseline_failing = state.get("baseline_failing_tests", ())
                    if baseline_failing and full_res.failure_category in {"none", "test_failure"}:
                        from app.execution.preflight_service import parse_failing_test_ids

                        actual_failing = parse_failing_test_ids(full_res.stdout, full_res.stderr)
                        if actual_failing and set(actual_failing).issubset(set(baseline_failing)):
                            full_res = full_res.model_copy(
                                update={"status": "passed", "exit_code": 0, "failure_category": "none"}
                            )
                    if full_res.status != "passed":
                        patched_res = full_res
        except Exception as error:
            diff_rec = DifferentialCheckResult(
                base_status="failed",
                base_exit_code=base_res.exit_code,
                patched_status="error",
                reproduced_on_base=True,
                passed_on_patched=False,
                production_patch_sha256=prod_sha,
                test_patch_sha256=test_sha,
                base_commit_sha=base_commit,
                expected_failure_classification="infrastructure_error",
                base_stdout_excerpt=base_out,
                base_stderr_excerpt=base_err,
                generated_test_paths=split.test_paths,
                summary=str(error) or "Patched differential execution failed.",
            )
            return {
                "differential_check": diff_rec,
                "failure": ExecutionFailure(
                    category="infrastructure_failure",
                    message=diff_rec.summary,
                    retryable=False,
                ),
            }

        patched_out, _ = sanitize_output(patched_res.stdout, 2048)
        patched_err, _ = sanitize_output(patched_res.stderr, 2048)
        patched_passed = patched_res.status == "passed"
        diff_rec = DifferentialCheckResult(
            base_status="failed",
            base_exit_code=base_res.exit_code,
            patched_status="passed" if patched_passed else ("error" if patched_res.status != "failed" else "failed"),
            patched_exit_code=patched_res.exit_code,
            reproduced_on_base=True,
            passed_on_patched=patched_passed,
            production_patch_sha256=prod_sha,
            test_patch_sha256=test_sha,
            base_commit_sha=base_commit,
            expected_failure_classification="reproduced",
            base_stdout_excerpt=base_out,
            base_stderr_excerpt=base_err,
            patched_stdout_excerpt=patched_out,
            patched_stderr_excerpt=patched_err,
            generated_test_paths=split.test_paths,
            summary=(
                "Regression reproduced on base commit and passed on patched commit."
                if patched_passed
                else "Regression reproduced on base commit, but patched commit failed tests."
            ),
        )
        if patched_passed:
            return {"test_result": patched_res, "differential_check": diff_rec, "failure": None}

        category = patched_res.failure_category if patched_res.failure_category != "none" else "test_failure"
        retryable = category in {"test_failure", "timeout"}
        return {
            "test_result": patched_res,
            "differential_check": diff_rec,
            "failure": ExecutionFailure(
                category=category,
                message=patched_res.stderr or f"patched execution ended with status {patched_res.status}",
                retryable=retryable,
            ),
        }

    def _analyze_result(self, state: ExecutionGraphState) -> ExecutionGraphState:
        leased_key = state.get("leased_cache_key")
        if leased_key is not None:
            self._hybrid_provisioner.release_lease(leased_key)
            active_leases = state.get("_active_leases")
            if active_leases is not None and leased_key in active_leases:
                active_leases.remove(leased_key)
        meta_dir = state.get("repo_metadata_path")
        if meta_dir is not None:
            shutil.rmtree(meta_dir, ignore_errors=True)
            active_meta = state.get("_active_meta_dirs")
            if active_meta is not None and meta_dir in active_meta:
                active_meta.remove(meta_dir)
        cleaned, cleanup_error = self._workspace_manager.cleanup_safely(state.get("workspace"))
        failure = state.get("failure")
        record = AttemptRecord(
            attempt=state["attempt"],
            patch_id=state["current_patch_id"],
            patch=state["current_patch"],
            patch_application=state.get("patch_application"),
            command_selection=state.get("command_selection"),
            test_result=state.get("test_result"),
            failure=failure,
            cleanup_succeeded=cleaned,
            cleanup_error=cleanup_error,
        )
        attempts = (*state.get("attempts", ()), record)

        if failure is None:
            return {"attempts": attempts, "workspace": None, "final_status": "success"}

        if failure.category == "unsupported_repository":
            return {"attempts": attempts, "workspace": None, "final_status": "unsupported"}
        if failure.category == "dependency_unavailable":
            return {"attempts": attempts, "workspace": None, "final_status": "blocked"}
        if failure.category in PERMANENT_FAILURE_CATEGORIES or not failure.retryable:
            return {"attempts": attempts, "workspace": None, "final_status": "failed"}
        if self._model is None:
            return {"attempts": attempts, "workspace": None, "final_status": "failed"}
        if state["attempt"] >= state["max_attempts"]:
            return {"attempts": attempts, "workspace": None, "final_status": "retry_exhausted"}

        return {"attempts": attempts, "workspace": None, "final_status": "failed"}

    def _reflection(self, state: ExecutionGraphState) -> ExecutionGraphState:
        assert self._model is not None
        last_attempt = state["attempts"][-1]
        test_res = last_attempt.test_result
        excerpt_raw = ""
        if test_res is not None:
            excerpt_raw = "\n".join(part for part in (test_res.stdout, test_res.stderr) if part)
        excerpt, _ = sanitize_output(excerpt_raw, 2000)
        failure = last_attempt.failure
        category: FailureCategory = failure.category if failure is not None else "test_failure"
        raw_summary = failure.message if failure is not None else "tests failed"
        safe_summary, _ = sanitize_output(raw_summary, 512)
        feedback_obj = ReflectionFeedback(
            attempt=last_attempt.attempt,
            summary=safe_summary,
            failure_category=category,
            test_output_excerpt=excerpt,
            affected_paths=state["allowed_paths"],
        )
        locked_test_diff = state.get("locked_test_diff")
        current_diff_for_feedback = state["current_patch"].unified_diff
        if locked_test_diff:
            try:
                cur_split = split_candidate_patch(current_diff_for_feedback)
                if cur_split.production_diff.strip():
                    current_diff_for_feedback = cur_split.production_diff
            except ValueError:
                pass
        feedback_messages = (
            f"attempt={feedback_obj.attempt}",
            f"category={feedback_obj.failure_category}",
            f"summary={feedback_obj.summary}",
            f"current_patch_diff={current_diff_for_feedback}",
            f"output={feedback_obj.test_output_excerpt}",
            *(
                (
                    "constraint=Do NOT modify, remove, or weaken tests in tests/. Modify production code only. "
                    "Fix the production code so the locked tests pass (for example, check input validation order or error handling).",
                )
                if locked_test_diff
                else ()
            ),
        )
        try:
            new_patch = self._model.generate_patch(
                state["issue_analysis"],
                state["plan"],
                state["evidence"],
                feedback_messages,
            )
        except Exception as error:
            safe_err, _ = sanitize_output(str(error) or type(error).__name__, 200)
            logger.warning(
                "m4_reflection_patch_generation_failed attempt=%s exception_class=%s error=%s",
                last_attempt.attempt,
                type(error).__name__,
                safe_err,
            )
            return {
                "reflection": feedback_obj,
                "failure": ExecutionFailure(
                    category="infrastructure_failure",
                    message=f"correction patch generation failed ({type(error).__name__}): {safe_err}",
                    retryable=False,
                ),
                "final_status": "failed",
            }

        new_patch = CandidatePatch(
            unified_diff=normalize_patch_hunk_counts(new_patch.unified_diff),
            rationale=new_patch.rationale,
        )
        allowed_new_tests = {
            change.path for change in state["plan"].changes if change.change_type == "create_test"
        }
        allowed_new_sources = {
            change.path for change in state["plan"].changes if change.change_type == "create_file"
        }
        validation = validate_patch(
            new_patch.unified_diff,
            set(state["allowed_paths"]),
            allowed_new_test_paths=allowed_new_tests,
            allowed_new_source_paths=allowed_new_sources,
        )
        if not validation.valid:
            logger.warning(
                "m4_reflection_patch_validation_failed attempt=%s errors=%s",
                last_attempt.attempt,
                "; ".join(validation.errors),
            )
            return {
                "reflection": feedback_obj,
                "failure": ExecutionFailure(
                    category="patch_validation_failed",
                    message="; ".join(validation.errors),
                    retryable=False,
                ),
                "final_status": "failed",
            }

        if locked_test_diff:
            try:
                new_split = split_candidate_patch(new_patch.unified_diff)
            except ValueError as error:
                logger.warning(
                    "m4_reflection_split_failed attempt=%s error=%s",
                    last_attempt.attempt,
                    error,
                )
                return {
                    "reflection": feedback_obj,
                    "failure": ExecutionFailure(
                        category="patch_validation_failed",
                        message=f"Reflection patch failed split validation: {error}",
                        retryable=False,
                    ),
                    "final_status": "failed",
                }
            if not new_split.generated_test_diff and new_split.production_diff.strip():
                combined_diff = new_split.production_diff.rstrip("\n") + "\n" + locked_test_diff
                new_patch = CandidatePatch(
                    unified_diff=combined_diff,
                    rationale=new_patch.rationale,
                )
            elif new_split.generated_test_diff != locked_test_diff:
                logger.warning(
                    "m4_reflection_locked_test_modified attempt=%s",
                    last_attempt.attempt,
                )
                return {
                    "reflection": feedback_obj,
                    "failure": ExecutionFailure(
                        category="patch_validation_failed",
                        message="Reflection modified, removed, or weakened locked regression tests.",
                        retryable=False,
                    ),
                    "final_status": "failed",
                }

        return {
            "reflection": feedback_obj,
            "current_patch": new_patch,
            "current_patch_id": _patch_id(new_patch),
            "attempt": state["attempt"] + 1,
            "failure": None,
        }

    def _build_report(self, state: ExecutionGraphState) -> ExecutionGraphState:
        attempts = state.get("attempts", ())
        last = attempts[-1] if attempts else None
        patch_app = last.patch_application if last else None
        cmd_sel = last.command_selection if last else None
        test_res = last.test_result if last else None
        failure = state.get("failure") or (last.failure if last else None)

        if patch_app is None:
            app_status = "not_attempted"
        elif patch_app.applied:
            app_status = "applied"
        else:
            app_status = "failed"

        if test_res is None:
            exec_status = "not_run"
        elif test_res.status == "passed":
            exec_status = "passed"
        elif test_res.status == "timeout":
            exec_status = "timeout"
        else:
            exec_status = "failed"

        if last is None:
            cleanup_status = "not_needed"
        elif last.cleanup_succeeded:
            cleanup_status = "cleaned"
        else:
            cleanup_status = "failed"

        prov_res = state.get("provisioning_result")
        res_rec = state.get("resolution_record")
        prov_err_code = (
            prov_res.error_code
            if prov_res is not None and prov_res.error_code != "none"
            else (failure.error_code if failure is not None else None)
        )
        report = FinalExecutionReport(
            repository_id=state["repository_id"],
            expected_commit_sha=state["expected_commit_sha"],
            patch_id=last.patch_id if last else state["current_patch_id"],
            attempt=last.attempt if last else 0,
            patch_application_status=app_status,
            test_command_id=cmd_sel.command_id if cmd_sel else None,
            test_exit_code=test_res.exit_code if test_res else None,
            execution_status=exec_status,
            stdout=test_res.stdout if test_res else "",
            stderr=test_res.stderr if test_res else "",
            duration_seconds=sum(
                item.test_result.duration_seconds for item in attempts if item.test_result is not None
            ),
            resource_limits=state["docker_config"],
            cleanup_status=cleanup_status,
            failure_category=failure.category if failure is not None else "none",
            final_status=state.get("final_status", "failed"),
            attempts=attempts,
            final_patch=last.patch if last else state.get("current_patch"),
            provisioning_status=prov_res.status if prov_res is not None else None,
            provisioning_error_code=prov_err_code,
            dependency_resolution_record=res_rec.model_dump(mode="json") if res_rec is not None else None,
            validation_strategy=state.get("validation_strategy"),
            differential_check=state.get("differential_check"),
        )
        return {"report": report}

    @staticmethod
    def _continue_if_no_failure(state: ExecutionGraphState) -> str:
        return "stop" if state.get("failure") is not None else "continue"

    def _route_after_analysis(self, state: ExecutionGraphState) -> str:
        if state.get("failure") is None:
            return "success"
        if state.get("final_status") in {"unsupported", "blocked", "retry_exhausted"}:
            return "stop"
        failure = state["failure"]
        if failure is None or not failure.retryable or self._model is None:
            return "stop"
        if state["attempt"] >= state["max_attempts"]:
            return "stop"
        return "retry"
