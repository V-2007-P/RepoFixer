"""Focused tests for Markdown/README selection, chunking, indexing, and retrieval."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from app.core.config import FileSelectionSettings, IndexingSettings
from app.ingestion.models import IngestionRecord, RepositoryRequest
from app.ingestion.selection import PythonFileSelector
from app.models.repository import SingleInstanceLock, SqliteRepositoryStore
from app.rag.indexing import RepositoryIndexingCoordinator
from app.rag.markdown import MarkdownChunker


class _FakeIngestion:
    def __init__(self, workspace: Path, sha: str) -> None:
        self.workspace = workspace
        self.sha = sha

    def ingest(self, request: RepositoryRequest) -> IngestionRecord:
        return IngestionRecord(
            repository_url=request.repository_url,
            resolved_commit_sha=self.sha,
            branch=request.branch,
            workspace_path=self.workspace,
            operation_id=uuid4(),
        )

    def cleanup(self, record: IngestionRecord) -> None:
        pass


class _NoOpVectors:
    def __init__(self) -> None:
        self.upserted = []

    def initialize(self) -> None:
        pass

    def upsert(self, chunks, vectors) -> None:
        self.upserted.extend(chunks)

    def delete(self, repository_id: str, commit_sha: str) -> None:
        pass

    def health_check(self) -> bool:
        return True


class _FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> tuple[list[float], ...]:
        return tuple([0.1, 0.2, 0.3, 0.4] for _ in texts)


def test_1_markdown_chunker_preserves_headings_line_ranges_and_fences() -> None:
    md = (
        "# Project Title\n"
        "Intro line\n\n"
        "## Setup and Installation\n"
        "```bash\n"
        "# comment inside code fence\n"
        "python -m venv venv\n"
        "```\n"
        "Run `python server.py`.\n"
    )
    chunks = MarkdownChunker().chunk_text(
        md,
        relative_path="README.md",
        repository_id="repo-1",
        commit_sha="a" * 40,
    )
    assert len(chunks) == 2
    assert chunks[0].path == "README.md"
    assert chunks[0].language == "markdown"
    assert chunks[0].symbol_type == "markdown_section"
    assert chunks[0].symbol_name == "Project Title"
    assert chunks[0].line_start == 1
    assert chunks[0].line_end == 3

    assert chunks[1].symbol_name == "Project Title > Setup and Installation"
    assert chunks[1].parent_symbol == "Project Title"
    assert chunks[1].line_start == 4
    assert chunks[1].line_end == 9
    assert "# comment inside code fence" in chunks[1].content


def test_2_selector_keeps_python_default_and_supports_markdown(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Docs\nSetup steps\n", encoding="utf-8")
    (tmp_path / "._README.md").write_text("appledouble", encoding="utf-8")

    py_sel = PythonFileSelector(FileSelectionSettings()).select(tmp_path)
    assert [f.relative_path.as_posix() for f in py_sel.files] == ["app.py"]

    md_sel = PythonFileSelector(FileSelectionSettings(), suffixes=(".md", ".markdown")).select(tmp_path)
    assert [f.relative_path.as_posix() for f in md_sel.files] == ["README.md"]


def test_3_indexing_and_retrieval_surface_readme_chunks_for_doc_issues(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "server.py").write_text("def predict():\n    return 42\n", encoding="utf-8")
    (ws / "README.md").write_text(
        "# House Price Prediction\n\n"
        "## Setup and Installation\n"
        "Create a virtual environment and install flask, numpy, scikit-learn.\n"
        "Run python server.py to start the prediction app.\n",
        encoding="utf-8",
    )

    store = SqliteRepositoryStore(tmp_path / "repo.db")
    repo, _ = store.register_repository(
        canonical_url="https://github.com/V-2007-P/House_price_Prediction.git",
        full_name="V-2007-P/House_price_Prediction",
        default_branch="main",
    )
    sha = "b" * 40
    vectors = _NoOpVectors()
    coord = RepositoryIndexingCoordinator(
        store=store,
        lock=SingleInstanceLock(tmp_path / "repofixer.lock"),
        settings=IndexingSettings(qdrant_url="http://127.0.0.1:6333"),
        ingestion_service=_FakeIngestion(ws, sha),  # type: ignore[arg-type]
        vector_backend=vectors,  # type: ignore[arg-type]
        embedder_factory=_FakeEmbedder,  # type: ignore[arg-type]
        allow_external_embedding=True,
        gemini_api_key_provider=lambda: "fake-key",
    )
    coord.startup()
    try:
        job = coord.enqueue_indexing(repo.repository_id, branch="main")
        import time
        deadline = time.monotonic() + 10.0
        updated = store.get_job(job.job_id)
        while time.monotonic() < deadline and updated is not None and updated.status not in {"ready", "failed"}:
            time.sleep(0.05)
            updated = store.get_job(job.job_id)
        assert updated is not None and updated.status == "ready"
        assert updated.files_selected == 2
        assert any(c.path == "README.md" for c in vectors.upserted)

        hits = coord.snapshot.bm25.search(
            "README setup virtual environment flask prediction",
            repository_id=str(repo.repository_id),
            commit_sha=sha,
            top_k=5,
        )
        assert any(h.chunk.path == "README.md" for h in hits)

        py_hits = coord.snapshot.bm25.search(
            "predict",
            repository_id=str(repo.repository_id),
            commit_sha=sha,
            top_k=5,
        )
        assert any(h.chunk.path == "server.py" for h in py_hits)
    finally:
        coord.shutdown()
