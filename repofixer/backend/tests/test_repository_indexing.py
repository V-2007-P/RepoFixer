"""M6.2 concurrency, recovery, snapshot, and FastAPI integration tests."""

from __future__ import annotations

import multiprocessing
import os
import subprocess
import threading
import time
from datetime import timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.api.app import create_app
from app.core.config import ApiSettings, ApprovalSettings, IndexingSettings, IngestionSettings
from app.core.errors import IndexingConflictError, PreflightError, QueueFullError
from app.ingestion.git_client import GitCloneResult
from app.ingestion.service import RepositoryIngestionService
from app.models.repository import SingleInstanceLock, SqliteRepositoryStore, utc_now
from app.rag.indexing import RepositoryIndexingCoordinator
from app.rag.models import CodeChunk, RetrievalHit
from app.rag.qdrant import QdrantError
from app.rag.retrieval import RetrievalResponse


def _make_git_repo(repo_dir: Path, content: str = "def repair_cache():\n    return 42\n") -> str:
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": "/var/empty",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", str(repo_dir)], check=True, capture_output=True, env=env)
    (repo_dir / "src").mkdir(exist_ok=True)
    (repo_dir / "src" / "mod.py").write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "init"], check=True, capture_output=True, env=env)
    return subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


class _LocalCopyGitClient:
    def __init__(self, source_map: dict[str, tuple[Path, str]]) -> None:
        self._map = source_map

    def clone(self, repository_url: str, destination: Path, revision: str | None) -> GitCloneResult:
        src, sha = self._map[repository_url]
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "src").mkdir(exist_ok=True)
        (destination / "src" / "mod.py").write_text(
            (src / "src" / "mod.py").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        return GitCloneResult(resolved_commit_sha=sha, branch="main")


class _FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> tuple[list[float], ...]:
        return tuple([0.1] * 768 for _ in texts)

    def embed_query(self, query: str) -> list[float]:
        return [0.1] * 768


class _FakeVectorBackend:
    def __init__(self) -> None:
        self.points: dict[tuple[str, str], tuple[CodeChunk, ...]] = {}
        self.deleted: list[tuple[str, str]] = []
        self.healthy = True
        self.fail_delete = False
        self.upsert_entered = threading.Event()
        self.upsert_release: threading.Event | None = None

    def initialize(self) -> None:
        pass

    def upsert(self, chunks: tuple[CodeChunk, ...], vectors: tuple[list[float], ...]) -> None:
        self.upsert_entered.set()
        if self.upsert_release is not None:
            self.upsert_release.wait(timeout=5.0)
        if chunks:
            key = (chunks[0].repository_id, chunks[0].commit_sha)
            self.points[key] = chunks

    def delete(self, repository_id: str, commit_sha: str) -> None:
        if self.fail_delete:
            raise QdrantError("Qdrant unreachable at http://127.0.0.1:6333")
        self.deleted.append((repository_id, commit_sha))
        self.points.pop((repository_id, commit_sha), None)

    def health_check(self) -> bool:
        return self.healthy


def _flock_holder(lock_path_str: str, ready_ev, stop_ev) -> None:
    lock = SingleInstanceLock(Path(lock_path_str))
    lock.acquire()
    ready_ev.set()
    stop_ev.wait(timeout=10.0)
    lock.release()


def _flock_contender(lock_path_str: str) -> str:
    lock = SingleInstanceLock(Path(lock_path_str))
    try:
        lock.acquire()
        lock.release()
        return "acquired"
    except RuntimeError as exc:
        return f"blocked:{exc}"


def test_1_two_process_flock_exclusion(tmp_path: Path) -> None:
    lock_path = tmp_path / "repofixer.lock"
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Event()
    stop = ctx.Event()
    holder = ctx.Process(target=_flock_holder, args=(str(lock_path), ready, stop))
    holder.start()
    try:
        assert ready.wait(timeout=5.0)
        with ctx.Pool(processes=1) as pool:
            res = pool.apply(_flock_contender, (str(lock_path),))
        assert res.startswith("blocked:")
    finally:
        stop.set()
        holder.join(timeout=5.0)

    with ctx.Pool(processes=1) as pool:
        res_after = pool.apply(_flock_contender, (str(lock_path),))
    assert res_after == "acquired"


def test_2_queue_capacity_duplicate_and_startup_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "repo.db"
    lock_path = tmp_path / "repo.lock"
    store = SqliteRepositoryStore(db_path)

    r1, _ = store.register_repository(full_name="o/r1", canonical_url="https://github.com/o/r1.git")
    r2, _ = store.register_repository(full_name="o/r2", canonical_url="https://github.com/o/r2.git")
    r3, _ = store.register_repository(full_name="o/r3", canonical_url="https://github.com/o/r3.git")

    j1 = store.enqueue_job(r1.repository_id, max_total_non_terminal=2)
    with pytest.raises(IndexingConflictError):
        store.enqueue_job(r1.repository_id, max_total_non_terminal=2)
    j2 = store.enqueue_job(r2.repository_id, max_total_non_terminal=2)
    with pytest.raises(QueueFullError):
        store.enqueue_job(r3.repository_id, max_total_non_terminal=2)

    # Claim j1 (active) and leave j2 queued, then simulate restart
    claimed = store.claim_queued_job(j1.job_id, worker_id="w1", attempt_token="tok1", lease_ttl_seconds=60)
    assert claimed is not None

    src_repo = tmp_path / "src_r2"
    sha2 = _make_git_repo(src_repo, "def hello_world():\n    return 1\n")
    vectors = _FakeVectorBackend()
    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(lock_path),
        ingestion_service=RepositoryIngestionService(
            IngestionSettings(),
            git_client=_LocalCopyGitClient({"https://github.com/o/r2.git": (src_repo, sha2)}),
        ),
        vector_backend=vectors,
        embedder_factory=lambda: _FakeEmbedder(),
        allow_external_embedding=True,
        gemini_api_key_provider=lambda: "test-key",
    )
    coord.startup()
    try:
        # Wait for restored j2 to complete
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            job2 = store.get_job(j2.job_id)
            if job2 and job2.status == "ready":
                break
            time.sleep(0.05)
        job1_after = store.get_job(j1.job_id)
        job2_after = store.get_job(j2.job_id)
        assert job1_after is not None and job1_after.status == "failed"
        assert job1_after.error_code == "interrupted_by_restart"
        assert job2_after is not None and job2_after.status == "ready"
    finally:
        coord.shutdown()


def test_3_worker_heartbeat_and_stale_ownership(tmp_path: Path) -> None:
    db_path = tmp_path / "repo.db"
    store = SqliteRepositoryStore(db_path)
    repo, _ = store.register_repository(full_name="o/r", canonical_url="https://github.com/o/r.git")
    job = store.enqueue_job(repo.repository_id)
    claimed = store.claim_queued_job(job.job_id, worker_id="w1", attempt_token="tok1", lease_ttl_seconds=30)
    assert claimed is not None
    assert store.renew_lease(job.job_id, worker_id="w1", attempt_token="tok1", lease_ttl_seconds=30) is True
    assert store.renew_lease(job.job_id, worker_id="w1", attempt_token="wrong", lease_ttl_seconds=30) is False
    assert (
        store.update_job_stage(
            job.job_id,
            worker_id="w1",
            attempt_token="wrong",
            lease_ttl_seconds=30,
            new_status="parsing",
        )
        is None
    )


def test_4_and_5_qdrant_upsert_race_with_deletion_and_late_write_cleanup(tmp_path: Path) -> None:
    db_path = tmp_path / "repo.db"
    store = SqliteRepositoryStore(db_path)
    src = tmp_path / "src"
    sha = _make_git_repo(src, "def race_fn():\n    return 9\n")

    vectors = _FakeVectorBackend()
    vectors.upsert_release = threading.Event()
    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "repo.lock"),
        settings=IndexingSettings(qdrant_timeout_seconds=0.1),
        ingestion_service=RepositoryIngestionService(
            IngestionSettings(),
            git_client=_LocalCopyGitClient({"https://github.com/o/race.git": (src, sha)}),
        ),
        vector_backend=vectors,
        embedder_factory=lambda: _FakeEmbedder(),
        allow_external_embedding=True,
        gemini_api_key_provider=lambda: "test-key",
    )
    coord.startup()
    try:
        repo, _, _ = coord.connect_repository(repository_url="https://github.com/o/race", auto_index=True)
        assert vectors.upsert_entered.wait(timeout=5.0)

        def _release_soon() -> None:
            time.sleep(0.05)
            assert vectors.upsert_release is not None
            vectors.upsert_release.set()

        threading.Thread(target=_release_soon, daemon=True).start()
        coord.delete_repository(repo.repository_id)

        assert store.get_repository(repo.repository_id) is None
        assert str(repo.repository_id) not in coord.snapshot.active_commits
        assert any(rid == str(repo.repository_id) for rid, _ in vectors.deleted)

        # Simulate late remote write appearing after first delete; pending_vector_cleanups sweeps it
        chunk = CodeChunk.build(
            repository_id=str(repo.repository_id),
            commit_sha=sha,
            path="src/mod.py",
            symbol_name="race_fn",
            symbol_type="function",
            parent_symbol=None,
            module_name="src.mod",
            line_start=1,
            line_end=2,
            content="def race_fn():\n    return 9\n",
        )
        vectors.points[(str(repo.repository_id), sha)] = (chunk,)
        time.sleep(0.15)
        coord.run_due_vector_cleanups()
        assert (str(repo.repository_id), sha) not in vectors.points
    finally:
        coord.shutdown()


def test_6_sqlite_commit_failure_preserves_previous_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "repo.db"
    store = SqliteRepositoryStore(db_path)
    src = tmp_path / "src"
    sha1 = _make_git_repo(src, "def old_fn():\n    return 1\n")
    vectors = _FakeVectorBackend()
    git_map = {"https://github.com/o/snap.git": (src, sha1)}
    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "repo.lock"),
        ingestion_service=RepositoryIngestionService(IngestionSettings(), git_client=_LocalCopyGitClient(git_map)),
        vector_backend=vectors,
        embedder_factory=lambda: _FakeEmbedder(),
        allow_external_embedding=True,
        gemini_api_key_provider=lambda: "test-key",
    )
    coord.startup()
    try:
        repo, _, _ = coord.connect_repository(repository_url="https://github.com/o/snap", auto_index=True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            r = store.get_repository(repo.repository_id)
            if r and r.status == "ready":
                break
            time.sleep(0.05)
        prev_snap = coord.snapshot
        assert prev_snap.active_commits[str(repo.repository_id)] == sha1

        sha2 = _make_git_repo(src, "def new_fn():\n    return 2\n")
        git_map["https://github.com/o/snap.git"] = (src, sha2)
        monkeypatch.setattr(store, "publish_ready_index", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("disk full")))
        job2 = coord.enqueue_indexing(repo.repository_id)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            j = store.get_job(job2.job_id)
            if j and j.status == "failed":
                break
            time.sleep(0.05)

        assert coord.snapshot.active_commits[str(repo.repository_id)] == sha1
        assert coord.snapshot.bm25.search("old_fn", str(repo.repository_id), sha1)
        assert not coord.snapshot.bm25.search("new_fn", str(repo.repository_id), sha2)
    finally:
        coord.shutdown()


def test_7_and_8_reader_and_stale_worker_blocked_by_deletion(tmp_path: Path) -> None:
    db_path = tmp_path / "repo.db"
    store = SqliteRepositoryStore(db_path)
    src = tmp_path / "src"
    sha = _make_git_repo(src, "def reader_fn():\n    return 7\n")
    vectors = _FakeVectorBackend()
    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "repo.lock"),
        ingestion_service=RepositoryIngestionService(
            IngestionSettings(),
            git_client=_LocalCopyGitClient({"https://github.com/o/read.git": (src, sha)}),
        ),
        vector_backend=vectors,
        embedder_factory=lambda: _FakeEmbedder(),
        allow_external_embedding=True,
        gemini_api_key_provider=lambda: "test-key",
    )
    coord.startup()
    try:
        repo, _, _ = coord.connect_repository(repository_url="https://github.com/o/read", auto_index=True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            r = store.get_repository(repo.repository_id)
            if r and r.status == "ready":
                break
            time.sleep(0.05)

        search_entered = threading.Event()
        search_release = threading.Event()
        hit_chunk = CodeChunk.build(
            repository_id=str(repo.repository_id),
            commit_sha=sha,
            path="src/mod.py",
            symbol_name="reader_fn",
            symbol_type="function",
            parent_symbol=None,
            module_name="src.mod",
            line_start=1,
            line_end=2,
            content="def reader_fn():\n    return 7\n",
        )

        def _slow_qdrant_search(*args, **kwargs):
            search_entered.set()
            search_release.wait(timeout=5.0)
            return (RetrievalHit(chunk=hit_chunk, score=0.9, source="dense", rank=1, source_scores={}),)

        coord._qdrant_adapter.search = _slow_qdrant_search  # type: ignore[method-assign]

        reader_error: list[Exception] = []

        def _reader() -> None:
            try:
                coord.retrieve(repository_id=repo.repository_id, query="reader_fn", query_embedder=_FakeEmbedder())
            except Exception as exc:
                reader_error.append(exc)

        t = threading.Thread(target=_reader)
        t.start()
        assert search_entered.wait(timeout=5.0)
        coord.delete_repository(repo.repository_id)
        search_release.set()
        t.join(timeout=5.0)
        assert reader_error and isinstance(reader_error[0], IndexingConflictError)
    finally:
        coord.shutdown()


def test_9_to_11_two_repos_concurrent_publish_and_reconnect_new_uuid(tmp_path: Path) -> None:
    db_path = tmp_path / "repo.db"
    store = SqliteRepositoryStore(db_path)
    src_a = tmp_path / "src_a"
    src_b = tmp_path / "src_b"
    sha_a = _make_git_repo(src_a, "def alpha_func():\n    return 1\n")
    sha_b = _make_git_repo(src_b, "def beta_func():\n    return 2\n")

    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "repo.lock"),
        settings=IndexingSettings(max_active_jobs=2),
        ingestion_service=RepositoryIngestionService(
            IngestionSettings(),
            git_client=_LocalCopyGitClient(
                {
                    "https://github.com/o/alpha.git": (src_a, sha_a),
                    "https://github.com/o/beta.git": (src_b, sha_b),
                }
            ),
        ),
        vector_backend=_FakeVectorBackend(),
        embedder_factory=lambda: _FakeEmbedder(),
        allow_external_embedding=True,
        gemini_api_key_provider=lambda: "test-key",
    )
    coord.startup()
    try:
        repo_a, _, _ = coord.connect_repository(repository_url="https://github.com/o/alpha", auto_index=True)
        repo_b, _, _ = coord.connect_repository(repository_url="https://github.com/o/beta", auto_index=True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            ra = store.get_repository(repo_a.repository_id)
            rb = store.get_repository(repo_b.repository_id)
            if ra and rb and ra.status == "ready" and rb.status == "ready":
                break
            time.sleep(0.05)

        snap = coord.snapshot
        assert str(repo_a.repository_id) in snap.active_commits
        assert str(repo_b.repository_id) in snap.active_commits
        assert snap.bm25.search("alpha_func", str(repo_a.repository_id), sha_a)
        assert snap.bm25.search("beta_func", str(repo_b.repository_id), sha_b)

        old_id = repo_a.repository_id
        coord.delete_repository(old_id)
        assert str(old_id) not in coord.snapshot.active_commits
        assert str(repo_b.repository_id) in coord.snapshot.active_commits

        repo_a_new, _, created = coord.connect_repository(repository_url="https://github.com/o/alpha", auto_index=True)
        assert created is True
        assert repo_a_new.repository_id != old_id
    finally:
        coord.shutdown()


def test_12_fastapi_endpoints_auth_preflight_and_validation(tmp_path: Path) -> None:
    db_path = tmp_path / "api.db"
    store = SqliteRepositoryStore(db_path)
    src = tmp_path / "src"
    sha = _make_git_repo(src, "def api_fn():\n    return 5\n")

    coord_disabled = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "api.lock"),
        ingestion_service=RepositoryIngestionService(
            IngestionSettings(),
            git_client=_LocalCopyGitClient({"https://github.com/o/api.git": (src, sha)}),
        ),
        vector_backend=_FakeVectorBackend(),
        embedder_factory=lambda: _FakeEmbedder(),
        allow_external_embedding=False,
        gemini_api_key_provider=lambda: "",
    )
    app = create_app(
        api_settings=ApiSettings(),
        approval_settings=ApprovalSettings(db_path=db_path),
        coordinator=coord_disabled,
        store=store,
        api_token="test-api-token",
    )

    with TestClient(app) as client:
        assert client.get("/api/v1/repositories").status_code == 401
        headers = {"Authorization": "Bearer test-api-token"}
        assert client.get("/api/v1/repositories", headers=headers).status_code == 200

        bad_url = client.post(
            "/api/v1/repositories",
            headers=headers,
            json={"repository_url": "file:///etc/passwd", "auto_index": False},
        )
        assert bad_url.status_code == 422

        disabled = client.post(
            "/api/v1/repositories",
            headers=headers,
            json={"repository_url": "https://github.com/o/api", "auto_index": True},
        )
        assert disabled.status_code == 503
        assert disabled.json()["code"] == "embedding_disabled"
        assert str(db_path) not in disabled.text

        reg = client.post(
            "/api/v1/repositories",
            headers=headers,
            json={"repository_url": "https://github.com/o/api", "auto_index": False},
        )
        assert reg.status_code == 201
        body = reg.json()
        repo_id = body["repository_id"]
        assert UUID(repo_id)
        assert "/private/" not in reg.text and str(tmp_path) not in reg.text

        listed = client.get("/api/v1/repositories", headers=headers)
        assert listed.status_code == 200 and len(listed.json()["items"]) == 1

        deleted = client.delete(f"/api/v1/repositories/{repo_id}", headers=headers)
        assert deleted.status_code == 200 and deleted.json()["deleted"] is True
        assert client.get(f"/api/v1/repositories/{repo_id}", headers=headers).status_code == 404


def test_13_stale_worker_blocked_from_bm25_publication_after_deletion(tmp_path: Path) -> None:
    db_path = tmp_path / "repo.db"
    store = SqliteRepositoryStore(db_path)
    src = tmp_path / "src"
    sha = _make_git_repo(src, "def stale_pub():\n    return 1\n")
    vectors = _FakeVectorBackend()
    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "repo.lock"),
        ingestion_service=RepositoryIngestionService(
            IngestionSettings(),
            git_client=_LocalCopyGitClient({"https://github.com/o/stale.git": (src, sha)}),
        ),
        vector_backend=vectors,
        embedder_factory=lambda: _FakeEmbedder(),
        allow_external_embedding=True,
        gemini_api_key_provider=lambda: "test-key",
    )

    entered_publish = threading.Event()
    release_publish = threading.Event()
    orig_publish = store.publish_ready_index

    def _gated_publish(**kwargs):
        entered_publish.set()
        release_publish.wait(timeout=5.0)
        return orig_publish(**kwargs)

    store.publish_ready_index = _gated_publish  # type: ignore[method-assign]
    coord.startup()
    try:
        repo, _, _ = coord.connect_repository(repository_url="https://github.com/o/stale", auto_index=True)
        assert entered_publish.wait(timeout=5.0)
        # Wait briefly or release after deletion marks tombstone; note delete_repository acquires _index_publish_lock
        # so we test mark_repository_deleting revoking attempt_token before worker enters publish_ready_index.
        release_publish.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if str(repo.repository_id) in coord.snapshot.active_commits:
                break
            time.sleep(0.02)

        # Now test direct stale publish after deletion revokes ownership
        entered_publish.clear()
        release_publish.clear()
        src2 = tmp_path / "src2"
        sha2 = _make_git_repo(src2, "def stale_pub2():\n    return 2\n")
        coord._ingestion = RepositoryIngestionService(
            IngestionSettings(),
            git_client=_LocalCopyGitClient({"https://github.com/o/stale.git": (src2, sha2)}),
        )
        job2 = coord.enqueue_indexing(repo.repository_id)
        assert entered_publish.wait(timeout=5.0)
        store.mark_repository_deleting(repo.repository_id)
        release_publish.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            j = store.get_job(job2.job_id)
            if j and j.status == "cancelled":
                break
            time.sleep(0.02)
        assert store.get_job(job2.job_id).status == "cancelled"  # type: ignore[union-attr]
        assert coord.snapshot.active_commits.get(str(repo.repository_id)) != sha2
    finally:
        coord.shutdown()


def test_14_two_repos_barriered_same_generation_rebuild_bm25(tmp_path: Path) -> None:
    db_path = tmp_path / "repo.db"
    store = SqliteRepositoryStore(db_path)
    src_a = tmp_path / "src_a"
    src_b = tmp_path / "src_b"
    sha_a = _make_git_repo(src_a, "def alpha_barrier():\n    return 1\n")
    sha_b = _make_git_repo(src_b, "def beta_barrier():\n    return 2\n")

    barrier = threading.Barrier(2, timeout=5.0)

    class _BarrierVectors(_FakeVectorBackend):
        def upsert(self, chunks: tuple[CodeChunk, ...], vectors: tuple[list[float], ...]) -> None:
            super().upsert(chunks, vectors)
            barrier.wait()

    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "repo.lock"),
        settings=IndexingSettings(max_active_jobs=2),
        ingestion_service=RepositoryIngestionService(
            IngestionSettings(),
            git_client=_LocalCopyGitClient(
                {
                    "https://github.com/o/ba.git": (src_a, sha_a),
                    "https://github.com/o/bb.git": (src_b, sha_b),
                }
            ),
        ),
        vector_backend=_BarrierVectors(),
        embedder_factory=lambda: _FakeEmbedder(),
        allow_external_embedding=True,
        gemini_api_key_provider=lambda: "test-key",
    )
    coord.startup()
    try:
        ra, _, _ = coord.connect_repository(repository_url="https://github.com/o/ba", auto_index=True)
        rb, _, _ = coord.connect_repository(repository_url="https://github.com/o/bb", auto_index=True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            r1 = store.get_repository(ra.repository_id)
            r2 = store.get_repository(rb.repository_id)
            if r1 and r2 and r1.status == "ready" and r2.status == "ready":
                break
            time.sleep(0.02)

        snap = coord.snapshot
        assert snap.generation == 3
        assert snap.bm25.search("alpha_barrier", str(ra.repository_id), sha_a)
        assert snap.bm25.search("beta_barrier", str(rb.repository_id), sha_b)
        with pytest.raises(TypeError):
            snap.active_commits["tamper"] = "bad"  # type: ignore[index]
    finally:
        coord.shutdown()


def test_15_to_17_qdrant_delete_failure_startup_tombstone_and_cleanup_retention(tmp_path: Path) -> None:
    db_path = tmp_path / "qfail.db"
    store = SqliteRepositoryStore(db_path)
    src = tmp_path / "src"
    sha = _make_git_repo(src, "def qfail_fn():\n    return 1\n")
    vectors = _FakeVectorBackend()
    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "qfail.lock"),
        settings=IndexingSettings(qdrant_timeout_seconds=0.1),
        ingestion_service=RepositoryIngestionService(
            IngestionSettings(),
            git_client=_LocalCopyGitClient({"https://github.com/o/qf.git": (src, sha)}),
        ),
        vector_backend=vectors,
        embedder_factory=lambda: _FakeEmbedder(),
        allow_external_embedding=True,
        gemini_api_key_provider=lambda: "test-key",
    )
    app = create_app(
        api_settings=ApiSettings(),
        approval_settings=ApprovalSettings(db_path=db_path),
        coordinator=coord,
        store=store,
        api_token="tok",
    )
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer tok"}
        reg = client.post("/api/v1/repositories", headers=headers, json={"repository_url": "https://github.com/o/qf", "auto_index": True})
        assert reg.status_code == 201
        repo_id = UUID(reg.json()["repository_id"])
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if store.get_repository(repo_id).status == "ready":  # type: ignore[union-attr]
                break
            time.sleep(0.02)

        vectors.fail_delete = True
        resp = client.delete(f"/api/v1/repositories/{repo_id}", headers=headers)
        assert resp.status_code == 503
        assert resp.json()["code"] == "qdrant_unavailable"
        assert "127.0.0.1:6333" not in resp.text
        assert store.get_repository(repo_id).status == "deleting"  # type: ignore[union-attr]

    # Restart while Qdrant is still down: startup must succeed and preserve pending cleanup
    coord2 = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "qfail.lock"),
        vector_backend=vectors,
    )
    coord2.startup()
    try:
        due = store.list_due_vector_cleanups(utc_now() + timedelta(days=1))
        assert len(due) >= 1
        entry_id = due[0].cleanup_id
        for _ in range(7):
            # Force due immediately by recording/calling bump + run_due_vector_cleanups
            for item in store.list_due_vector_cleanups(utc_now() + timedelta(days=1)):
                store.bump_vector_cleanup_attempt(item, utc_now() - timedelta(seconds=1))
            coord2.run_due_vector_cleanups()
        remaining = store.list_due_vector_cleanups(utc_now() + timedelta(days=1))
        assert any(item.cleanup_id == entry_id and item.attempts >= 7 for item in remaining)

        vectors.fail_delete = False
        for item in store.list_due_vector_cleanups(utc_now() + timedelta(days=1)):
            store.bump_vector_cleanup_attempt(item, utc_now() - timedelta(seconds=1))
        coord2.run_due_vector_cleanups()
        assert not store.list_due_vector_cleanups(utc_now() + timedelta(days=1))
    finally:
        coord2.shutdown()


def test_18_chunked_body_size_limit_and_selector_validation(tmp_path: Path) -> None:
    db_path = tmp_path / "lim.db"
    store = SqliteRepositoryStore(db_path)
    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "lim.lock"),
        vector_backend=_FakeVectorBackend(),
        allow_external_embedding=False,
    )
    app = create_app(
        api_settings=ApiSettings(max_request_bytes=1024),
        approval_settings=ApprovalSettings(db_path=db_path),
        coordinator=coord,
        store=store,
        api_token="tok",
    )

    def _oversized_chunks():
        for _ in range(10):
            yield b"x" * 200

    with TestClient(app) as client:
        headers = {"Authorization": "Bearer tok"}
        # Streaming/chunked body without Content-Length exceeding 1024 bytes
        chunked_resp = client.post("/api/v1/repositories", headers=headers, content=_oversized_chunks())
        assert chunked_resp.status_code == 413
        assert chunked_resp.json()["code"] == "payload_too_large"

        reg = client.post(
            "/api/v1/repositories",
            headers=headers,
            json={"repository_url": "https://github.com/o/lim", "auto_index": False},
        )
        repo_id = reg.json()["repository_id"]
        assert client.post(f"/api/v1/repositories/{repo_id}/index", headers=headers, json={"branch": "-bad"}).status_code == 422
        assert client.post(f"/api/v1/repositories/{repo_id}/index", headers=headers, json={"commit": "a b"}).status_code == 422
        assert client.post(f"/api/v1/repositories/{repo_id}/index", headers=headers, json={"branch": "main", "commit": "abc"}).status_code == 422
