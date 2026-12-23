"""Focused tests for bounded add_definition structured edits and offline replay of run 80312818."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.agents.ast_validator import validate_python_patch_structure
from app.agents.edit_resolver import EditResolutionError, resolve_add_definition_edit
from app.agents.models import (
    AddDefinitionEdit,
    CandidateEdits,
    CandidatePatch,
    Evidence,
    Finding,
    FixPlan,
    InvestigationReport,
    IssueAnalysis,
    IssueInput,
    PlannedChange,
)
from app.agents.patch_validator import validate_patch
from app.agents.source_window import GitSourceWindowProvider
from app.agents.workflow import IssueToPatchWorkflow
from app.core.config import AgentGenerationSettings, resolve_patch_strategy
from app.execution.models import ExecutionWorkspace
from app.execution.patch_applier import GitPatchApplier
from app.rag.models import CodeChunk, RetrievalHit
from app.rag.retrieval import RetrievalResponse


def _init_git_repo(repo: Path, files: dict[str, str]) -> str:
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def test_1_schema_validation_rejects_unsupported_fields_and_line_numbers() -> None:
    edit = AddDefinitionEdit(
        operation="add_definition",
        path="tests/test_sample.py",
        scope="module",
        position="after",
        anchor_symbol="test_existing",
        code="def test_new():\n    assert True\n",
    )
    assert edit.operation == "add_definition"

    # Reject line numbers or extra fields
    with pytest.raises(ValidationError):
        AddDefinitionEdit(  # type: ignore[call-arg]
            operation="add_definition",
            path="tests/test_sample.py",
            scope="module",
            position="after",
            anchor_symbol="test_existing",
            code="def test_new():\n    assert True\n",
            line_number=10,
        )

    # Reject unsupported operation, scope, position, unsafe path
    for kwargs in (
        {"operation": "modify_symbol"},
        {"scope": "class"},
        {"position": "before"},
        {"path": "../secret.py"},
        {"path": ".env"},
        {"anchor_symbol": "   "},
        {"code": "   \n"},
    ):
        base = {
            "operation": "add_definition",
            "path": "tests/test_sample.py",
            "scope": "module",
            "position": "after",
            "anchor_symbol": "test_existing",
            "code": "def test_new():\n    assert True\n",
        }
        base.update(kwargs)
        with pytest.raises(ValidationError):
            AddDefinitionEdit(**base)  # type: ignore[arg-type]


def test_2_feature_flag_defaults_to_diff_and_rejects_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PATCH_STRATEGY", raising=False)
    assert resolve_patch_strategy() == "diff"
    assert AgentGenerationSettings().patch_strategy == "diff"

    monkeypatch.setenv("PATCH_STRATEGY", "edits")
    assert resolve_patch_strategy() == "edits"
    assert AgentGenerationSettings().patch_strategy == "edits"

    monkeypatch.setenv("PATCH_STRATEGY", "structured")
    with pytest.raises(ValueError, match="invalid PATCH_STRATEGY"):
        resolve_patch_strategy()
    with pytest.raises((ValueError, ValidationError), match="invalid PATCH_STRATEGY"):
        AgentGenerationSettings()
    with pytest.raises(ValidationError):
        AgentGenerationSettings(patch_strategy="structured")  # type: ignore[arg-type]


def test_3_add_definition_after_function_preserves_anchor_and_applies_cleanly(tmp_path: Path) -> None:
    source = (
        "def test_first():\n"
        "    x = 1\n"
        "    assert x == 1\n"
        "\n"
        "\n"
        "def test_unrelated():\n"
        "    assert 2 == 2\n"
    )
    repo = tmp_path / "repo"
    head = _init_git_repo(repo, {"tests/test_sample.py": source})
    provider = GitSourceWindowProvider(repository_id="repo-1", commit_sha=head, workspace_path=repo)
    plan = FixPlan(
        proposed_change="Add empty test",
        changes=(PlannedChange(path="tests/test_sample.py", symbol_name="test_first", reason="add", change_type="modify"),),
    )
    edit = AddDefinitionEdit(
        operation="add_definition",
        path="tests/test_sample.py",
        anchor_symbol="test_first",
        code="def test_empty():\n    assert '' == ''\n",
    )

    resolved = resolve_add_definition_edit(edit, plan, "repo-1", head, provider)
    assert "def test_first():\n    x = 1\n    assert x == 1\n" in resolved.candidate_text
    assert "def test_unrelated():\n    assert 2 == 2\n" in resolved.candidate_text

    # Strict patch validation + AST validation + Git application
    assert validate_patch(resolved.unified_diff, {"tests/test_sample.py"}).valid is True
    assert validate_python_patch_structure(resolved.unified_diff, plan, "repo-1", head, provider).valid is True

    check = subprocess.run(
        ["git", "-C", str(repo), "apply", "--check", "-"],
        input=resolved.unified_diff,
        text=True,
        capture_output=True,
    )
    assert check.returncode == 0, check.stderr

    ws = ExecutionWorkspace(
        operation_id=uuid4(),
        repository_id="repo-1",
        expected_commit_sha=head,
        resolved_commit_sha=head,
        workspace_path=repo,
        attempt=1,
    )
    assert GitPatchApplier().apply(ws, CandidatePatch(unified_diff=resolved.unified_diff, rationale="ok"), {"tests/test_sample.py"}).applied is True
    assert (repo / "tests" / "test_sample.py").read_text(encoding="utf-8") == resolved.candidate_text


def test_4_decorated_function_anchor_includes_decorators_and_preserves_bytes(tmp_path: Path) -> None:
    source = (
        "import pytest\n\n\n"
        "@pytest.mark.parametrize('v', ['a', 'b'])\n"
        "@pytest.mark.slow\n"
        "def test_decorated(v):\n"
        "    assert len(v) == 1\n"
    )
    repo = tmp_path / "repo"
    head = _init_git_repo(repo, {"tests/test_dec.py": source})
    provider = GitSourceWindowProvider(repository_id="repo-1", commit_sha=head, workspace_path=repo)
    plan = FixPlan(
        proposed_change="Add test after decorated test",
        changes=(PlannedChange(path="tests/test_dec.py", symbol_name="test_decorated", reason="add", change_type="modify"),),
    )
    edit = AddDefinitionEdit(
        operation="add_definition",
        path="tests/test_dec.py",
        anchor_symbol="test_decorated",
        code="def test_empty_case():\n    assert '' == ''\n",
    )
    resolved = resolve_add_definition_edit(edit, plan, "repo-1", head, provider)
    assert resolved.candidate_text.startswith(source)
    assert validate_patch(resolved.unified_diff, {"tests/test_dec.py"}).valid is True
    assert validate_python_patch_structure(resolved.unified_diff, plan, "repo-1", head, provider).valid is True


def test_5_rejects_nested_method_missing_ambiguous_anchors_and_invalid_code(tmp_path: Path) -> None:
    source = (
        "def outer():\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner()\n"
        "\n\n"
        "class Box:\n"
        "    class InnerBox:\n"
        "        pass\n"
        "    def method_one(self):\n"
        "        return 2\n"
        "\n\n"
        "def dup():\n"
        "    return 1\n"
        "\n\n"
        "def container():\n"
        "    def dup():\n"
        "        return 2\n"
        "    return dup()\n"
    )
    repo = tmp_path / "repo"
    head = _init_git_repo(repo, {"tests/test_cases.py": source})
    provider = GitSourceWindowProvider(repository_id="repo-1", commit_sha=head, workspace_path=repo)
    plan = FixPlan(
        proposed_change="Add test",
        changes=(PlannedChange(path="tests/test_cases.py", symbol_name="outer", reason="add", change_type="modify"),),
    )

    for bad_anchor, expected_code in (
        ("inner", "invalid_anchor_scope"),
        ("method_one", "invalid_anchor_scope"),
        ("InnerBox", "invalid_anchor_scope"),
        ("does_not_exist", "anchor_not_found"),
        ("dup", "ambiguous_anchor"),
    ):
        edit = AddDefinitionEdit(
            operation="add_definition",
            path="tests/test_cases.py",
            anchor_symbol=bad_anchor,
            code="def test_ok():\n    assert True\n",
        )
        with pytest.raises(EditResolutionError) as exc:
            resolve_add_definition_edit(edit, plan, "repo-1", head, provider)
        assert exc.value.code == expected_code

    for bad_code in (
        "    def indented():\n        pass\n",
        "def broken(:\n    pass\n",
        "x = 1\n",
        "def ok():\n    pass\nx = 2\n",
    ):
        edit = AddDefinitionEdit(
            operation="add_definition",
            path="tests/test_cases.py",
            anchor_symbol="outer",
            code=bad_code,
        )
        with pytest.raises(EditResolutionError) as exc:
            resolve_add_definition_edit(edit, plan, "repo-1", head, provider)
        assert exc.value.code == "invalid_edit_code"


def test_6_workflow_selects_edits_strategy_and_does_not_fallback_on_failure(tmp_path: Path) -> None:
    source = "def test_first():\n    assert True\n"
    repo = tmp_path / "repo"
    head = _init_git_repo(repo, {"tests/test_wf.py": source})
    provider = GitSourceWindowProvider(repository_id="repo-1", commit_sha=head, workspace_path=repo)
    chunk = CodeChunk.build(
        repository_id="repo-1",
        commit_sha=head,
        path="tests/test_wf.py",
        symbol_name="test_first",
        symbol_type="function",
        parent_symbol=None,
        module_name="tests.test_wf",
        line_start=1,
        line_end=2,
        content=source,
    )
    hit = RetrievalHit(chunk=chunk, score=1.0, source="hybrid", rank=1, source_scores={})

    class _Ret:
        def retrieve(self, *args: object, **kwargs: object) -> RetrievalResponse:
            return RetrievalResponse((hit,), (), False)

    class _EditsModel:
        def __init__(self, bad: bool = False) -> None:
            self.bad = bad
            self.diff_called = False
            self.seen_feedbacks: list[tuple[str, ...]] = []

        def analyze_issue(self, issue: IssueInput) -> IssueAnalysis:
            return IssueAnalysis(outcome="actionable", summary="add", category="test", keywords=("empty",))

        def analyze_context(self, issue: IssueAnalysis, evidence: tuple[Evidence, ...]) -> InvestigationReport:
            return InvestigationReport(
                affected_components=("tests/test_wf.py",),
                findings=(Finding(summary="test", evidence=(("tests/test_wf.py", "test_first", 1, 2),), confidence=0.9),),
                unresolved_questions=(),
            )

        def plan_fix(self, issue: IssueAnalysis, inv: InvestigationReport, evidence: tuple[Evidence, ...]) -> FixPlan:
            return FixPlan(
                proposed_change="add",
                changes=(PlannedChange(path="tests/test_wf.py", symbol_name="test_first", reason="add", change_type="modify"),),
            )

        def generate_patch(self, *args: object, **kwargs: object) -> CandidatePatch:
            self.diff_called = True
            raise AssertionError("diff strategy must not be called when PATCH_STRATEGY=edits")

        def generate_edits(
            self,
            issue: IssueAnalysis,
            plan: FixPlan,
            evidence: tuple[Evidence, ...],
            feedback: tuple[str, ...],
        ) -> CandidateEdits:
            self.seen_feedbacks.append(feedback)
            anchor = "missing_symbol" if self.bad else "test_first"
            return CandidateEdits(
                edits=(
                    AddDefinitionEdit(
                        operation="add_definition",
                        path="tests/test_wf.py",
                        anchor_symbol=anchor,
                        code="def test_second():\n    assert 1 == 1\n",
                    ),
                ),
                rationale="structured edit",
            )

    ok_model = _EditsModel(bad=False)
    ok_res = IssueToPatchWorkflow(
        ok_model,
        _Ret(),
        settings=AgentGenerationSettings(patch_strategy="edits"),
        source_window_provider=provider,
    ).run(IssueInput(title="Empty", description="Add test"), "repo-1", head)
    assert ok_res.status == "success"
    assert ok_res.attempts == 1
    assert ok_model.diff_called is False
    assert ok_res.patch is not None and "+def test_second():\n" in ok_res.patch.unified_diff

    # Failure in edits strategy retries within edits and never silently falls back to diff
    bad_model = _EditsModel(bad=True)
    bad_res = IssueToPatchWorkflow(
        bad_model,
        _Ret(),
        settings=AgentGenerationSettings(patch_strategy="edits"),
        source_window_provider=provider,
    ).run(IssueInput(title="Empty", description="Add test"), "repo-1", head)
    assert bad_res.status == "retry_exhausted"
    assert bad_res.attempts == 3
    assert bad_model.diff_called is False
    assert bad_res.validation is not None and "anchor_not_found" in bad_res.validation.errors


def test_7_offline_replay_of_run_80312818_produces_valid_isolated_patch(tmp_path: Path) -> None:
    pinned_repo = Path("/private/tmp/repofixer-ingestion/python-atomicwrites")
    pinned_file = pinned_repo / "tests" / "test_atomicwrites.py"
    if not pinned_file.exists():
        pytest.skip("pinned python-atomicwrites checkout not present on this host")

    pinned_commit = subprocess.check_output(
        ["git", "-C", str(pinned_repo), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    assert pinned_commit == "4183999d9b7e81af85dee070d5311299bdf5164c"

    original_text = pinned_file.read_text(encoding="utf-8")
    read_only_provider = GitSourceWindowProvider(
        repository_id="aa46f392-2d27-4992-860b-70f9632fe6ec",
        commit_sha=pinned_commit,
        workspace_path=pinned_repo,
    )
    plan = FixPlan(
        proposed_change="Add empty file handling test after test_replace_simultaneously_created_file",
        changes=(
            PlannedChange(
                path="tests/test_atomicwrites.py",
                symbol_name="test_replace_simultaneously_created_file",
                reason="add module-level test",
                change_type="modify",
            ),
        ),
    )
    fixture_code = (
        "def test_empty_file_handling(tmpdir):\n"
        "    fname = tmpdir.join('empty')\n"
        "    with atomic_write(str(fname)) as f:\n"
        "        pass\n"
        "    assert fname.read() == ''\n"
    )
    edit = AddDefinitionEdit(
        operation="add_definition",
        path="tests/test_atomicwrites.py",
        scope="module",
        position="after",
        anchor_symbol="test_replace_simultaneously_created_file",
        code=fixture_code,
    )

    resolved = resolve_add_definition_edit(
        edit,
        plan,
        "aa46f392-2d27-4992-860b-70f9632fe6ec",
        pinned_commit,
        read_only_provider,
    )
    assert validate_patch(resolved.unified_diff, {"tests/test_atomicwrites.py"}).valid is True
    assert (
        validate_python_patch_structure(
            resolved.unified_diff,
            plan,
            "aa46f392-2d27-4992-860b-70f9632fe6ec",
            pinned_commit,
            read_only_provider,
        ).valid
        is True
    )

    # Verify AST placement & byte-for-byte preservation of original anchor
    orig_anchor = (
        "def test_replace_simultaneously_created_file(tmpdir):\n"
        "    fname = tmpdir.join('ha')\n"
        "    with atomic_write(str(fname), overwrite=True) as f:\n"
        "        f.write('hoho')\n"
        "        fname.write('harhar')\n"
        "        assert fname.read() == 'harhar'\n"
        "    assert fname.read() == 'hoho'\n"
        "    assert len(tmpdir.listdir()) == 1\n"
    )
    assert orig_anchor in resolved.candidate_text
    tree = ast.parse(resolved.candidate_text, filename="tests/test_atomicwrites.py")
    top_names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert top_names.index("test_empty_file_handling") == top_names.index("test_replace_simultaneously_created_file") + 1
    assert top_names.index("test_dont_remove_simultaneously_created_file") == top_names.index("test_empty_file_handling") + 1

    # Apply in an isolated temporary Git repository (never mutating pinned_repo)
    isolated_repo = tmp_path / "isolated_atomicwrites"
    iso_head = _init_git_repo(isolated_repo, {"tests/test_atomicwrites.py": original_text})
    ws = ExecutionWorkspace(
        operation_id=uuid4(),
        repository_id="aa46f392-2d27-4992-860b-70f9632fe6ec",
        expected_commit_sha=iso_head,
        resolved_commit_sha=iso_head,
        workspace_path=isolated_repo,
        attempt=1,
    )
    apply_res = GitPatchApplier().apply(
        ws,
        CandidatePatch(unified_diff=resolved.unified_diff, rationale="offline replay"),
        {"tests/test_atomicwrites.py"},
    )
    assert apply_res.applied is True
    assert (isolated_repo / "tests" / "test_atomicwrites.py").read_text(encoding="utf-8") == resolved.candidate_text


def test_8_wire_candidate_edits_schema_avoids_unsupported_json_keywords() -> None:
    import json
    from google.genai import _transformers  # type: ignore[import-untyped]
    from app.agents.workflow import _WireCandidateEdits

    raw_schema = _WireCandidateEdits.model_json_schema()
    dumped = json.dumps(raw_schema)
    assert '"additionalProperties"' not in dumped
    assert '"const"' not in dumped
    assert "additionalProperties" not in raw_schema
    assert raw_schema["required"] == ["edits"]
    wire_edit_def = raw_schema["$defs"]["_WireAddDefinitionEdit"]
    assert "additionalProperties" not in wire_edit_def
    assert set(wire_edit_def["required"]) == {"operation", "path", "anchor_symbol", "code"}

    sdk_schema = _transformers.t_schema(None, _WireCandidateEdits)
    assert sdk_schema.additional_properties is None
    assert sdk_schema.required == ["edits"]
    item_schema = sdk_schema.properties["edits"].items
    assert item_schema.additional_properties is None
    assert set(item_schema.required) == {"operation", "path", "anchor_symbol", "code"}


def test_9_gemini_generate_edits_uses_wire_schema_and_enforces_strict_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from types import SimpleNamespace
    import google.genai as genai  # type: ignore[import-untyped]
    from app.agents.workflow import GeminiAgentModel, _WireCandidateEdits

    recorded_configs: list[dict[str, object]] = []
    next_payloads: list[str] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: dict[str, object]) -> SimpleNamespace:
            recorded_configs.append(config)
            return SimpleNamespace(text=next_payloads.pop(0))

    class _FakeClient:
        def __init__(self, *, api_key: str) -> None:
            self.models = _FakeModels()

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(genai, "Client", _FakeClient)

    model = GeminiAgentModel(
        "test-key",
        allow_external_code_generation=True,
        settings=AgentGenerationSettings(patch_strategy="edits"),
    )
    issue = IssueAnalysis(outcome="actionable", summary="Add test", category="test", keywords=("empty",))
    ev = (
        Evidence(
            repository_id="repo-1",
            commit_sha="abc",
            path="tests/test_sample.py",
            symbol_name="test_first",
            line_start=1,
            line_end=2,
            content="def test_first():\n    assert True\n",
            score=0.9,
            rank=1,
        ),
    )
    plan = FixPlan(
        proposed_change="Add test",
        changes=(PlannedChange(path="tests/test_sample.py", symbol_name="test_first", reason="add", change_type="modify"),),
    )

    # 1. Valid response uses _WireCandidateEdits on the wire and returns strict CandidateEdits
    next_payloads.append(
        json.dumps(
            {
                "edits": [
                    {
                        "operation": "add_definition",
                        "path": "tests/test_sample.py",
                        "scope": "module",
                        "position": "after",
                        "anchor_symbol": "test_first",
                        "code": "def test_empty():\n    assert '' == ''\n",
                    }
                ],
                "rationale": "ok",
            }
        )
    )
    res = model.generate_edits(issue, plan, ev, ())
    assert isinstance(res, CandidateEdits)
    assert res.edits[0].operation == "add_definition"
    assert recorded_configs[-1]["response_schema"] is _WireCandidateEdits

    # 2. Strict CandidateEdits rejects invalid/malformed wire payloads
    invalid_edits = [
        {"operation": "modify_symbol", "path": "tests/test_sample.py", "anchor_symbol": "test_first", "code": "def x(): pass"},
        {"operation": "add_definition", "path": "tests/test_sample.py", "scope": "class", "anchor_symbol": "test_first", "code": "def x(): pass"},
        {"operation": "add_definition", "path": "tests/test_sample.py", "position": "before", "anchor_symbol": "test_first", "code": "def x(): pass"},
        {"operation": "add_definition", "path": "tests/test_sample.py", "anchor_symbol": "test_first", "code": "def x(): pass", "line_number": 5},
        {"operation": "add_definition", "path": "tests/test_sample.py", "anchor_symbol": "test_first"},
        {"operation": "add_definition", "path": "../secret.py", "anchor_symbol": "test_first", "code": "def x(): pass"},
        {"operation": "add_definition", "path": "tests/test_sample.py", "anchor_symbol": "   ", "code": "def x(): pass"},
        {"operation": "add_definition", "path": "tests/test_sample.py", "anchor_symbol": "test_first", "code": "   \n"},
    ]
    for bad_edit in invalid_edits:
        next_payloads.append(json.dumps({"edits": [bad_edit], "rationale": "bad"}))
        with pytest.raises(ValidationError):
            model.generate_edits(issue, plan, ev, ())

    # 3. Existing diff strategy still uses CandidatePatch schema unchanged
    next_payloads.append(
        json.dumps(
            {
                "unified_diff": "diff --git a/tests/test_sample.py b/tests/test_sample.py\n--- a/tests/test_sample.py\n+++ b/tests/test_sample.py\n@@ -1,2 +1,3 @@\n def test_first():\n     assert True\n+    assert 1 == 1\n",
                "rationale": "diff ok",
            }
        )
    )
    diff_res = model.generate_patch(issue, plan, ev, ())
    assert isinstance(diff_res, CandidatePatch)
    assert recorded_configs[-1]["response_schema"] is CandidatePatch
