from __future__ import annotations

import pytest

from app.agents.models import CandidatePatch, Finding, FixPlan, InvestigationReport, IssueAnalysis, IssueInput, PlannedChange
from app.agents.patch_validator import validate_patch
from app.agents.workflow import AgentPrivacyError, GeminiAgentModel, IssueToPatchWorkflow
from app.rag.models import CodeChunk, RetrievalHit
from app.rag.retrieval import RetrievalResponse


def _diff(path: str = "src/cache.py") -> str:
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,1 +1,1 @@\n-return 1\n+return 2\n"


class _Retrieval:
    def __init__(self, hits: tuple[RetrievalHit, ...] = (), failure: bool = False) -> None: self.hits, self.failure = hits, failure
    def retrieve(self, *args, **kwargs):
        if self.failure: raise RuntimeError("offline")
        return RetrievalResponse(self.hits, (), False)


class _Model:
    def __init__(self, outcome: str = "actionable", patches: tuple[str, ...] = (_diff(),), bad_plan: bool = False, fail: bool = False) -> None:
        self.outcome, self.patches, self.bad_plan, self.fail, self.patch_calls = outcome, patches, bad_plan, fail, 0
    def analyze_issue(self, issue):
        if self.fail: raise RuntimeError("provider")
        return IssueAnalysis(outcome=self.outcome, summary="cache returns stale data", category="bug", observed_behavior="stale cache", keywords=("cache",))
    def analyze_context(self, issue, evidence):
        item = evidence[0]
        return InvestigationReport(affected_components=(item.path,), findings=(Finding(summary="cache implementation", evidence=((item.path, item.symbol_name, item.line_start, item.line_end),), confidence=0.8),))
    def plan_fix(self, issue, investigation, evidence):
        item = evidence[0]
        return FixPlan(proposed_change="fix cache", changes=(PlannedChange(path="other.py" if self.bad_plan else item.path, symbol_name=item.symbol_name, reason="stale value"),))
    def generate_patch(self, issue, plan, evidence, feedback):
        patch = self.patches[min(self.patch_calls, len(self.patches) - 1)]; self.patch_calls += 1
        return CandidatePatch(unified_diff=patch, rationale="test")


def _hits() -> tuple[RetrievalHit, ...]:
    chunk = CodeChunk.build(repository_id="repo", commit_sha="abc", path="src/cache.py", symbol_name="repair_cache", symbol_type="function", parent_symbol=None, module_name="src.cache", line_start=3, line_end=4, content="def repair_cache():\n    return 2\n")
    return (RetrievalHit(chunk=chunk, score=1.0, source="hybrid", rank=1, source_scores={}),)


def _run(model: _Model, retrieval: _Retrieval | None = None):
    return IssueToPatchWorkflow(model, retrieval or _Retrieval(_hits())).run(IssueInput(title="Stale cache", description="Cache is stale"), "repo", "abc")


def test_actionable_issue_runs_graph_and_returns_valid_candidate_patch() -> None:
    result = _run(_Model())
    assert result.status == "success" and result.patch and result.validation and result.validation.valid
    assert result.evidence[0].path == "src/cache.py" and result.attempts == 1


def test_issue_terminal_outcomes_do_not_retrieve() -> None:
    for outcome in ("insufficient_information", "unsupported_task", "no_fix_needed"):
        result = _run(_Model(outcome=outcome))
        assert result.status == outcome and result.attempts == 0


def test_missing_evidence_ungrounded_plan_and_failures_stop_safely() -> None:
    assert _run(_Model(), _Retrieval()).status == "insufficient_evidence"
    assert _run(_Model(bad_plan=True)).status == "insufficient_evidence"
    assert _run(_Model(fail=True)).status == "failed"
    assert _run(_Model(), _Retrieval(failure=True)).status == "failed"


def test_workflow_rejects_cross_revision_evidence_and_repository_mismatch() -> None:
    foreign = _hits()[0].model_copy(update={"chunk": _hits()[0].chunk.model_copy(update={"repository_id": "other"})})
    result = _run(_Model(), _Retrieval((foreign,)))
    assert result.status == "failed"
    with pytest.raises(ValueError, match="does not match"):
        IssueToPatchWorkflow(_Model(), _Retrieval(_hits())).run(IssueInput(title="x", description="y", repository_id="other"), "repo", "abc")


def test_context_requires_grounded_nonempty_findings() -> None:
    class EmptyContext(_Model):
        def analyze_context(self, issue, evidence):
            return InvestigationReport(affected_components=(), findings=())
    assert _run(EmptyContext()).status == "failed"


def test_patch_validation_rejects_unsafe_and_malformed_diffs() -> None:
    allowed = {"src/cache.py"}
    assert validate_patch("", allowed).valid is False
    assert validate_patch(_diff("../bad.py"), allowed).valid is False
    assert validate_patch(_diff("/tmp/bad.py"), allowed).valid is False
    assert validate_patch(_diff(".git/config"), {".git/config"}).valid is False
    assert validate_patch(_diff(".env"), {".env"}).valid is False
    assert validate_patch(_diff(".env.production"), {".env.production"}).valid is False
    assert validate_patch("not a diff", allowed).valid is False
    malformed_hunk = "diff --git a/src/cache.py b/src/cache.py\n--- a/src/cache.py\n+++ b/src/cache.py\n@@ invalid\n+oops\n"
    assert validate_patch(malformed_hunk, allowed).valid is False
    invalid_counts = "diff --git a/src/cache.py b/src/cache.py\n--- a/src/cache.py\n+++ b/src/cache.py\n@@ -1,2 +1,2 @@\n-return 1\n+return 2\n"
    assert validate_patch(invalid_counts, allowed).valid is False


def test_reflection_retries_then_succeeds_and_stops_after_three_attempts() -> None:
    retry = _Model(patches=("bad", _diff()))
    success = _run(retry)
    assert success.status == "success" and success.attempts == 2 and retry.patch_calls == 2
    exhausted = _run(_Model(patches=("bad", "bad", "bad", _diff())))
    assert exhausted.status == "retry_exhausted" and exhausted.attempts == 3


def test_gemini_adapter_requires_consent_and_blocks_suspected_secrets() -> None:
    issue = IssueInput(title="Stale cache", description="Cache is stale")
    with pytest.raises(AgentPrivacyError, match="disabled"):
        GeminiAgentModel("test-key", allow_external_code_generation=False).analyze_issue(issue)
    with pytest.raises(AgentPrivacyError, match="secret"):
        GeminiAgentModel("test-key", allow_external_code_generation=True).analyze_issue(
            IssueInput(title="Leak", description="token = 'synthetic-test-value'")
        )


def test_workflow_passes_typed_issue_input_to_model() -> None:
    class StrictIssueModel(_Model):
        def analyze_issue(self, issue):
            assert isinstance(issue, IssueInput)
            assert issue.model_dump_json()
            return super().analyze_issue(issue)

    result = _run(StrictIssueModel())
    assert result.status == "success"


def test_plan_provider_failure_returns_failed_not_insufficient_evidence() -> None:
    class FailingPlanner(_Model):
        def plan_fix(self, issue, investigation, evidence):
            raise RuntimeError("provider unavailable")

    result = _run(FailingPlanner())
    assert result.status == "failed"
    assert result.failure_reason == "fix planning failed"


def test_context_and_generation_failures_stop_before_downstream_nodes() -> None:
    class FailingContext(_Model):
        called_plan = False

        def analyze_context(self, issue, evidence):
            raise RuntimeError("provider error")

        def plan_fix(self, issue, investigation, evidence):
            self.called_plan = True
            return super().plan_fix(issue, investigation, evidence)

    context_model = FailingContext()
    context_result = _run(context_model)
    assert context_result.status == "failed"
    assert context_result.failure_reason == "context analysis failed"
    assert context_model.called_plan is False

    class FailingSecondPatch(_Model):
        def generate_patch(self, issue, plan, evidence, feedback):
            if self.patch_calls == 1:
                raise AgentPrivacyError("blocked")
            return super().generate_patch(issue, plan, evidence, feedback)

    gen_result = _run(FailingSecondPatch(patches=("bad", _diff())))
    assert gen_result.status == "failed"
    assert gen_result.failure_reason == "patch generation failed"


def test_malformed_retrieval_hit_returns_failed_status() -> None:
    bad_hit = _hits()[0].model_copy(update={"rank": 0})
    result = _run(_Model(), _Retrieval((bad_hit,)))
    assert result.status == "failed"
    assert result.failure_reason == "repository retrieval failed"


def test_patch_validation_rejects_oversized_case_variant_and_backslash_paths() -> None:
    assert validate_patch(_diff(), {"src/cache.py"}, max_bytes=10).valid is False
    assert validate_patch(_diff(".GIT/config"), {".GIT/config"}).valid is False
    assert validate_patch(_diff(".ENV"), {".ENV"}).valid is False
    assert validate_patch(_diff(".ENV.local"), {".ENV.local"}).valid is False
    assert validate_patch(_diff("src\\..\\bad.py"), {"src\\..\\bad.py"}).valid is False


def test_issue_10_grounding_accepts_subrange_and_qualified_symbol_and_rejects_ungrounded() -> None:
    from app.rag.models import CodeChunk, RetrievalHit

    util_chunk = CodeChunk(
        chunk_id="util-chunk-1",
        repository_id="repo-hp",
        commit_sha="37fc599d517b",
        path="util.py",
        module_name="util",
        symbol_name="get_estimated_price",
        symbol_type="function",
        parent_symbol="",
        line_start=8,
        line_end=19,
        content=(
            "def get_estimated_price(location,sqft,bhk,bath):\n"
            "    try:\n"
            "        loc_index = __data_columns.index(location.lower())\n"
            "    except:\n"
            "        loc_index = -1\n"
        ),
        language="python",
    )
    readme_chunk = CodeChunk(
        chunk_id="readme-chunk-1",
        repository_id="repo-hp",
        commit_sha="37fc599d517b",
        path="README.md",
        module_name="README",
        symbol_name="Bangalore House Price Prediction > Features",
        symbol_type="markdown_section",
        parent_symbol="",
        line_start=14,
        line_end=19,
        content="Predicts home prices using location, sqft, bhk, bath.",
        language="markdown",
    )
    hits = (
        RetrievalHit(chunk=util_chunk, score=0.95, rank=1, source="hybrid", match_reason="ast_symbol"),
        RetrievalHit(chunk=readme_chunk, score=0.60, rank=2, source="hybrid", match_reason="markdown"),
    )

    class _Issue10GroundedModel(_Model):
        def analyze_issue(self, issue):
            return IssueAnalysis(
                outcome="actionable",
                summary="Handle empty or whitespace-only location in util.get_estimated_price",
                category="Input Validation",
                expected_behavior="Strip whitespace and raise ValueError on empty or non-string location.",
                observed_behavior="Calls location.lower() without stripping or validating.",
                acceptance_criteria=("Raise ValueError for empty or whitespace-only location.",),
                keywords=("util.get_estimated_price", "location", "ValueError"),
            )

        def analyze_context(self, issue, evidence):
            return InvestigationReport(
                affected_components=("util.py",),
                findings=(
                    Finding(
                        summary="get_estimated_price calls location.lower() inside bare except without stripping.",
                        evidence=(("./util.py", "util.get_estimated_price", 10, 12),),
                        confidence=0.95,
                    ),
                ),
            )

        def plan_fix(self, issue, investigation, evidence):
            return FixPlan(
                proposed_change="Validate and strip location in util.get_estimated_price",
                changes=(
                    PlannedChange(
                        path="util.py",
                        change_type="modify",
                        symbol_name="get_estimated_price",
                        reason="Raise ValueError for non-string or empty/whitespace-only location.",
                    ),
                ),
            )

        def generate_patch(self, issue, plan, evidence, feedback):
            diff = (
                "diff --git a/util.py b/util.py\n"
                "--- a/util.py\n"
                "+++ b/util.py\n"
                "@@ -8,5 +8,8 @@ def get_estimated_price(location,sqft,bhk,bath):\n"
                "+    if not isinstance(location, str) or not location.strip():\n"
                "+        raise ValueError('location must be a non-empty string')\n"
                "+    location = location.strip()\n"
                "     try:\n"
                "         loc_index = __data_columns.index(location.lower())\n"
                "     except:\n"
                "         loc_index = -1\n"
            )
            return CandidatePatch(unified_diff=diff, rationale="Add location validation", citations=("util.py",))

    res = IssueToPatchWorkflow(_Issue10GroundedModel(), _Retrieval(hits)).run(
        IssueInput(
            title="Handle empty or whitespace-only location in util.get_estimated_price",
            description="Empty or whitespace-only location silently falls back to loc_index = -1.",
            repository_id="repo-hp",
        ),
        "repo-hp",
        "37fc599d517b",
    )
    assert res.status == "success"
    assert res.investigation is not None
    assert res.plan is not None
    assert res.plan.changes[0].path == "util.py"
    assert res.plan.changes[0].symbol_name == "get_estimated_price"

    # Unsupported claims (out-of-range line numbers, unknown file, wrong symbol) must still fail grounding!
    for bad_ev in (
        (("util.py", "get_estimated_price", 1, 12),),
        (("util.py", "get_estimated_price", 10, 25),),
        (("server.py", "predict_home_price", 13, 25),),
        (("util.py", "other_symbol", 8, 19),),
    ):
        class _BadContext(_Issue10GroundedModel):
            def analyze_context(self, issue, evidence):
                return InvestigationReport(
                    affected_components=("util.py",),
                    findings=(Finding(summary="ungrounded", evidence=bad_ev, confidence=0.5),),
                )
        bad_res = IssueToPatchWorkflow(_BadContext(), _Retrieval(hits)).run(
            IssueInput(title="Issue #10", description="Desc", repository_id="repo-hp"),
            "repo-hp",
            "37fc599d517b",
        )
        assert bad_res.status == "failed"
        assert bad_res.failure_reason == "context analysis was not grounded in evidence"
