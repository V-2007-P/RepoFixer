"""Focused unit and API tests for Phase 1 Repository Compatibility Engine."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from app.api.app import create_app
from app.core.config import (
    DEFAULT_PINNED_PYTHON_IMAGE,
    AgentGenerationSettings,
    ApiSettings,
    ApprovalSettings,
    ExecutionSettings,
    GitHubSettings,
    IndexingSettings,
    IngestionSettings,
)
from app.ingestion.compatibility import (
    RepositoryCompatibilityCache,
    RepositoryCompatibilityDetector,
)
from app.ingestion.models import IngestionRecord, RepositoryRequest
from app.models.repository import IndexingJobRecord, RepositoryRecord, SingleInstanceLock, SqliteRepositoryStore
from app.rag.indexing import RepositoryIndexingCoordinator


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_1_python_unittest_stdlib_repo_is_ready(tmp_path: Path) -> None:
    _write(tmp_path / "src" / "calc.py", "def add(a: int, b: int) -> int:\n    return a + b\n")
    _write(
        tmp_path / "tests" / "test_calc.py",
        "import unittest\n\nclass TestCalc(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(1 + 1, 2)\n",
    )

    profile, report = RepositoryCompatibilityDetector().analyze(
        tmp_path,
        execution_image=DEFAULT_PINNED_PYTHON_IMAGE,
    )

    assert profile.languages[0].name == "Python"
    assert profile.language_distribution == {"Python": 100.0}
    assert "unittest" in profile.test_frameworks
    assert "src_layout" in profile.layout_indicators
    assert "tests_dir" in profile.layout_indicators
    assert report.status == "ready"
    assert report.language_detection == "supported"
    assert report.code_analysis == "supported"
    assert report.patch_generation == "supported"
    assert report.test_execution == "supported"
    assert report.m4_ready is True
    assert report.detected_execution_strategy == "python_unittest"
    assert report.blocking_reasons == ()


def test_2_python_pytest_repo_checks_docker_image_and_external_deps(tmp_path: Path) -> None:
    _write(tmp_path / "pyproject.toml", "[tool.pytest.ini_options]\ntestpaths = ['tests']\n")
    _write(tmp_path / "app.py", "def ok() -> bool:\n    return True\n")
    _write(tmp_path / "tests" / "test_app.py", "import pytest\n\ndef test_ok():\n    assert True\n")

    detector = RepositoryCompatibilityDetector()

    # Base slim image lacks pytest -> partially_supported + M4 blocked
    _, report_slim = detector.analyze(tmp_path, execution_image=DEFAULT_PINNED_PYTHON_IMAGE)
    assert report_slim.status == "partially_supported"
    assert report_slim.test_execution == "blocked"
    assert report_slim.m4_ready is False
    assert report_slim.detected_execution_strategy == "pytest"
    assert any("EXECUTION_DOCKER_IMAGE" in hint for hint in report_slim.remediation_hints)

    # Trusted pytest image -> ready
    pytest_image = "repofixer-python-test@sha256:a8d36e3b60bb83810b23a7ac4a0256ad719edd42aef8b356bac948683333a500"
    _, report_pytest = detector.analyze(tmp_path, execution_image=pytest_image)
    assert report_pytest.status == "ready"
    assert report_pytest.m4_ready is True
    assert report_pytest.test_execution == "supported"

    # Adding external dependency blocks M4 offline execution
    _write(tmp_path / "requirements.txt", "numpy>=1.26\n")
    profile_deps, report_deps = detector.analyze(tmp_path, execution_image=pytest_image)
    assert "requirements.txt" in profile_deps.dependency_manifests
    assert "NumPy" in profile_deps.frameworks
    assert report_deps.status == "partially_supported"
    assert report_deps.test_execution == "blocked"
    assert report_deps.m4_ready is False
    assert any("numpy" in reason.lower() for reason in report_deps.blocking_reasons)


def test_3_python_top_level_network_and_missing_tests_detected_without_execution(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    _write(
        tmp_path / "preprocess.py",
        (
            "import nltk\n"
            "import pandas as pd\n"
            "nltk.download('punkt')\n"
            "df = pd.read_csv('dataset/Resume.csv')\n"
            f"open({str(marker)!r}, 'w').write('ran')\n"
        ),
    )
    _write(tmp_path / "requirements.txt", "\n")

    profile, report = RepositoryCompatibilityDetector().analyze(
        tmp_path,
        execution_image=DEFAULT_PINNED_PYTHON_IMAGE,
    )

    assert not marker.exists()
    risk_codes = {r.code for r in profile.risk_indicators}
    assert "top_level_network_call" in risk_codes
    assert "top_level_file_io" in risk_codes
    assert "empty_manifest" in risk_codes
    assert "missing_test_suite" in risk_codes
    assert report.status == "partially_supported"
    assert report.m4_ready is False
    assert report.test_execution == "blocked"


def test_4_js_ts_repo_is_detection_only_and_unsupported_for_patching(tmp_path: Path) -> None:
    _write(
        tmp_path / "package.json",
        '{"name": "web-app", "dependencies": {"next": "15.0.0", "react": "19.0.0"}, "devDependencies": {"vitest": "2.0.0"}}',
    )
    _write(tmp_path / "package-lock.json", "{}")
    _write(tmp_path / "tsconfig.json", "{}")
    _write(tmp_path / "src" / "index.ts", "export const x: number = 1;\n")
    _write(tmp_path / "src" / "helper.js", "export const y = 2;\n")

    profile, report = RepositoryCompatibilityDetector().analyze(tmp_path)

    lang_names = {lang.name for lang in profile.languages}
    assert lang_names == {"TypeScript", "JavaScript"}
    assert "Next.js" in profile.frameworks
    assert "React" in profile.frameworks
    assert "vitest" in profile.test_frameworks
    assert "npm" in profile.package_managers
    assert "package.json" in profile.dependency_manifests
    assert report.status == "unsupported"
    assert report.language_detection == "detection_only"
    assert report.code_analysis == "unsupported"
    assert report.patch_generation == "unsupported"
    assert report.test_execution == "unsupported"
    assert report.m4_ready is False


def test_5_symlinks_are_ignored_during_detection(tmp_path: Path) -> None:
    outside = tmp_path / "outside.py"
    _write(outside, "SECRET = 'do-not-read'\n")
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    _write(repo_dir / "main.py", "print('hello')\n")
    (repo_dir / "escape.py").symlink_to(outside)

    profile, _ = RepositoryCompatibilityDetector().analyze(repo_dir)
    assert profile.languages[0].file_count == 1


class _FakeIngestion:
    def __init__(self, workspace: Path) -> None:
        self._workspace = workspace

    def ingest(self, request: RepositoryRequest) -> IngestionRecord:
        return IngestionRecord(
            repository_url=request.repository_url,
            resolved_commit_sha=request.commit or "4183999d9b7e81af85dee070d5311299bdf5164c",
            branch=request.branch,
            workspace_path=self._workspace,
            operation_id=uuid4(),
        )

    def cleanup(self, record: IngestionRecord) -> None:
        return None


def test_6_compatibility_api_endpoint_auth_and_summary_integration(tmp_path: Path) -> None:
    workspace = tmp_path / "fake_repo"
    _write(workspace / "calc.py", "def add(a: int, b: int) -> int:\n    return a + b\n")
    _write(workspace / "tests" / "test_calc.py", "import unittest\n")

    db_path = tmp_path / "repofixer.db"
    store = SqliteRepositoryStore(db_path)
    repo, _ = store.register_repository(
        full_name="owner/calc",
        canonical_url="https://github.com/owner/calc.git",
        default_branch="main",
    )
    repo_id = repo.repository_id
    commit_sha = "4183999d9b7e81af85dee070d5311299bdf5164c"

    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "repofixer.lock"),
        settings=IndexingSettings(qdrant_url="http://127.0.0.1:6333"),
        ingestion_service=_FakeIngestion(workspace),  # type: ignore[arg-type]
        compatibility_cache=RepositoryCompatibilityCache(tmp_path / "compat_cache"),
    )

    app = create_app(
        api_settings=ApiSettings(allowed_origins=("http://127.0.0.1:3000",)),
        approval_settings=ApprovalSettings(db_path=db_path),
        indexing_settings=IndexingSettings(qdrant_url="http://127.0.0.1:6333"),
        store=store,
        coordinator=coord,
        agent_settings=AgentGenerationSettings(),
        execution_settings=ExecutionSettings(),
        github_settings=GitHubSettings(),
        lock_path=tmp_path / "repofixer.lock",
        api_token="operator-secret-token",
        load_env=False,
    )

    client = TestClient(app)
    auth = {"Authorization": "Bearer operator-secret-token"}
    with client:
        unauth = client.get(f"/api/v1/repositories/{repo_id}/compatibility")
        assert unauth.status_code == 401

        res = client.get(f"/api/v1/repositories/{repo_id}/compatibility", headers=auth)
        assert res.status_code == 200
        body = res.json()
        assert body["repository_id"] == str(repo_id)
        assert body["commit_sha"] == commit_sha
        assert body["report"]["status"] == "ready"
        assert body["report"]["m4_ready"] is True
        assert str(tmp_path) not in res.text

        # Cached compatibility is also surfaced on RepositorySummary
        repo_res = client.get(f"/api/v1/repositories/{repo_id}", headers=auth)
        assert repo_res.status_code == 200
        assert repo_res.json()["compatibility"]["report"]["status"] == "ready"


class _CountingSlowIngestion:
    def __init__(self, workspaces: dict[str, Path], delay_seconds: float = 0.08) -> None:
        self._workspaces = workspaces
        self._delay = delay_seconds
        self._lock = threading.Lock()
        self.calls: dict[str, int] = {}

    def ingest(self, request: RepositoryRequest) -> IngestionRecord:
        with self._lock:
            self.calls[request.repository_url] = self.calls.get(request.repository_url, 0) + 1
        time.sleep(self._delay)
        return IngestionRecord(
            repository_url=request.repository_url,
            resolved_commit_sha="4183999d9b7e81af85dee070d5311299bdf5164c",
            branch=request.branch,
            workspace_path=self._workspaces[request.repository_url],
            operation_id=uuid4(),
        )

    def cleanup(self, record: IngestionRecord) -> None:
        return None


def test_7_concurrent_compatibility_requests_single_flight_and_independence(tmp_path: Path) -> None:
    ws_a = tmp_path / "repo_a"
    _write(ws_a / "calc.py", "def add(a: int, b: int) -> int:\n    return a + b\n")
    _write(ws_a / "tests" / "test_calc.py", "import unittest\n")

    ws_b = tmp_path / "repo_b"
    _write(ws_b / "index.ts", "export const x = 1;\n")

    db_path = tmp_path / "repofixer.db"
    store = SqliteRepositoryStore(db_path)
    repo_a, _ = store.register_repository(
        full_name="owner/a",
        canonical_url="https://github.com/owner/a.git",
        default_branch="main",
    )
    repo_b, _ = store.register_repository(
        full_name="owner/b",
        canonical_url="https://github.com/owner/b.git",
        default_branch="main",
    )

    fake_ingestion = _CountingSlowIngestion(
        {
            "https://github.com/owner/a.git": ws_a,
            "https://github.com/owner/b.git": ws_b,
        }
    )
    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "repofixer.lock"),
        settings=IndexingSettings(qdrant_url="http://127.0.0.1:6333"),
        ingestion_service=fake_ingestion,  # type: ignore[arg-type]
        compatibility_cache=RepositoryCompatibilityCache(tmp_path / "compat_cache"),
    )

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures_a = [pool.submit(coord.get_compatibility, repo_a.repository_id) for _ in range(4)]
        future_b = pool.submit(coord.get_compatibility, repo_b.repository_id)
        results_a = [f.result() for f in futures_a]
        result_b = future_b.result()

    assert fake_ingestion.calls["https://github.com/owner/a.git"] == 1
    assert fake_ingestion.calls["https://github.com/owner/b.git"] == 1
    assert all(r.report.status == "ready" for r in results_a)
    assert result_b.report.status == "unsupported"


def test_8_atomic_compatibility_cache_write_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_dir = tmp_path / "compat_cache"
    cache = RepositoryCompatibilityCache(cache_dir)
    repo_id = uuid4()

    ws = tmp_path / "repo"
    _write(ws / "calc.py", "def add(a: int, b: int) -> int:\n    return a + b\n")
    _write(ws / "tests" / "test_calc.py", "import unittest\n")

    from app.ingestion.compatibility import build_compatibility_result

    first = build_compatibility_result(
        repository_id=repo_id,
        commit_sha="1111111111111111111111111111111111111111",
        workspace_path=ws,
    )
    cache.save(first)
    assert list(cache_dir.glob("*.tmp")) == []
    loaded = cache.get(repo_id, expected_commit_sha="1111111111111111111111111111111111111111")
    assert loaded is not None

    # Simulate os.replace failure -> temp file is cleaned up and original cache entry stays intact
    second = build_compatibility_result(
        repository_id=repo_id,
        commit_sha="2222222222222222222222222222222222222222",
        workspace_path=ws,
    )

    def _boom(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("app.ingestion.compatibility.os.replace", _boom)
    with pytest.raises(OSError, match="disk full"):
        cache.save(second)

    assert list(cache_dir.glob("*.tmp")) == []
    still_first = cache.get(repo_id, expected_commit_sha="1111111111111111111111111111111111111111")
    assert still_first is not None
