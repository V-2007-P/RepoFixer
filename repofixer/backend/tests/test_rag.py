from __future__ import annotations

from pathlib import Path

import pytest

from app.parsing.python_ast import PythonAstParser
from app.rag.chunking import PythonChunker
from app.rag.benchmark import run_benchmark
from app.rag.embeddings import EmbeddingError, EmbeddingPrivacyError, GeminiEmbeddingService, select_embeddable_documents
from app.rag.evaluation import evaluate_rankings
from app.rag.lexical import BM25Index
from app.rag.models import CodeChunk, RetrievalHit
from app.rag.qdrant import QdrantError, QdrantHttpAdapter
from app.rag.retrieval import HybridRetrievalService, RetrievalError, HeuristicReranker, expand_parent_context, reciprocal_rank_fusion
from app.rag.vector_store import MemoryVectorStore


def _chunks():
    module = PythonAstParser().parse_source(
        "import pathlib as paths\n\nclass Cache:\n    def get(self, key):\n        return key\n\ndef repair_cache():\n    return Cache()\n",
        Path("src/cache.py"),
    )
    return PythonChunker().chunk(module, "repo", "commit")


def test_chunking_preserves_traceability_import_aliases_and_is_deterministic() -> None:
    chunks = _chunks()
    assert [chunk.symbol_name for chunk in chunks] == ["Cache", "Cache.get", "repair_cache"]
    assert all(chunk.repository_id == "repo" and chunk.commit_sha == "commit" for chunk in chunks)
    assert chunks[0].imports == ("import pathlib as paths",)
    assert chunks == PythonChunker().chunk(PythonAstParser().parse_source("import pathlib as paths\n\nclass Cache:\n    def get(self, key):\n        return key\n\ndef repair_cache():\n    return Cache()\n", "src/cache.py"), "repo", "commit")


def test_chunker_splits_large_symbol_at_line_boundary() -> None:
    source = "def huge():\n" + "    value = '" + ("x" * 80) + "'\n" + "    return value\n"
    chunks = PythonChunker(max_chars=50).chunk(PythonAstParser().parse_source(source, "huge.py"), "repo", "commit")
    assert len(chunks) > 1
    assert chunks[0].line_start == 1
    assert chunks[1].line_start > chunks[0].line_start


def test_chunk_ranges_preserve_decorated_original_source_lines() -> None:
    source = "@decorator\ndef long_name():\n    one = 1\n    two = 2\n    return one + two\n"
    chunks = PythonChunker(max_chars=30).chunk(PythonAstParser().parse_source(source, "decorated.py"), "repo", "commit")
    assert [(chunk.line_start, chunk.line_end) for chunk in chunks] == [(1, 2), (3, 4), (5, 5)]
    with pytest.raises(ValueError):
        CodeChunk.build(repository_id="repo", commit_sha="commit", path="x.py", symbol_name="x", symbol_type="function", parent_symbol=None, module_name="x", line_start=2, line_end=1, content="x")


class _FakeEmbeddingProvider:
    def __init__(self, failures: int = 0) -> None:
        self.calls = 0
        self.failures = failures

    def embed(self, texts: list[str], model: str, dimensions: int, task_type: str) -> list[list[float]]:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("temporary provider failure")
        return [[float(index)] * dimensions for index, _ in enumerate(texts, 1)]


def test_embedding_batches_retries_and_caches() -> None:
    provider = _FakeEmbeddingProvider(failures=1)
    service = GeminiEmbeddingService(provider, batch_size=2, allow_external_code_embedding=True, sleep=lambda _: None)
    assert len(service.embed_documents(["one", "two", "one"])) == 3
    assert provider.calls == 2
    service.embed_documents(["one"])
    assert provider.calls == 2


def test_embedding_provider_failure_is_bounded() -> None:
    with pytest.raises(EmbeddingError):
        GeminiEmbeddingService(_FakeEmbeddingProvider(failures=3), attempts=3, allow_external_code_embedding=True, sleep=lambda _: None).embed_documents(["one"])


def test_bm25_memory_vector_hybrid_rerank_and_context_expansion() -> None:
    chunks = _chunks()
    lexical = BM25Index()
    lexical.rebuild(chunks)
    lexical_hits = lexical.search("repair cache", "repo", "commit")
    store = MemoryVectorStore(dimensions=2)
    store.upsert(chunks, tuple([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]))
    dense_hits = store.search([0.0, 1.0], "repo", "commit")
    fused = reciprocal_rank_fusion(lexical_hits, dense_hits)
    reranked = HeuristicReranker().rerank("repair cache", fused)
    expanded = expand_parent_context((next(hit for hit in reranked if hit.chunk.symbol_name == "Cache.get"),), reranked)
    assert any(hit.chunk.symbol_name == "repair_cache" for hit in lexical_hits)
    assert reranked[0].source == "reranked"
    assert "pre_rerank_rank" in reranked[0].source_scores
    assert {hit.chunk.symbol_name for hit in expanded} == {"Cache.get", "Cache"}
    store.delete("repo", "commit")
    assert not store.search([0.0, 1.0], "repo", "commit")


def test_qdrant_adapter_has_stable_point_ids_and_scoped_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = QdrantHttpAdapter("http://qdrant.test", dimensions=2)
    calls: list[tuple[str, str, dict]] = []
    monkeypatch.setattr(adapter, "_request", lambda method, path, payload: calls.append((method, path, payload)) or {"result": []})
    chunk = _chunks()[0]
    adapter.upsert((chunk,), ([1.0, 0.0],))
    adapter.delete("repo", "commit")
    assert QdrantHttpAdapter._point_id(chunk.chunk_id) == QdrantHttpAdapter._point_id(chunk.chunk_id)
    assert calls[0][2]["points"][0]["payload"]["repository_id"] == "repo"
    assert calls[1][2]["filter"]["must"][1]["match"]["value"] == "commit"


def test_qdrant_initializes_and_searches_only_in_requested_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = QdrantHttpAdapter("http://qdrant.test", dimensions=2)
    chunk = _chunks()[0]
    calls: list[tuple[str, str, dict]] = []
    monkeypatch.setattr(adapter, "_request", lambda method, path, payload: calls.append((method, path, payload)) or {"result": {"points": [{"score": 0.9, "payload": chunk.model_dump(mode="json")} ]}})
    adapter.initialize()
    hits = adapter.search([1.0, 0.0], "repo", "commit")
    assert calls[0][2]["vectors"] == {"size": 2, "distance": "Cosine"}
    assert hits[0].chunk.chunk_id == chunk.chunk_id
    assert calls[-1][2]["filter"]["must"][0]["match"]["value"] == "repo"
    with pytest.raises(ValueError):
        adapter.delete("", "commit")


def test_qdrant_rejects_malformed_and_unsuccessful_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = QdrantHttpAdapter("http://qdrant.test", dimensions=2)
    monkeypatch.setattr(adapter, "_request", lambda *args: {"status": "error"})
    with pytest.raises(QdrantError): adapter.initialize()
    monkeypatch.setattr(adapter, "_request", lambda *args: {"result": [{}]})
    with pytest.raises(QdrantError): adapter.search([1.0, 0.0], "repo", "commit")


def test_offline_evaluation_metrics_are_reproducible() -> None:
    metrics = evaluate_rankings((("q1", ("a",), ("a", "b")), ("q2", ("b",), ("a", "b"))), k=2)
    assert metrics.recall_at_k == 1.0
    assert metrics.precision_at_k == 0.5
    assert metrics.mrr == 0.75
    assert 0 < metrics.ndcg_at_k < 1
    assert metrics.latency_ms >= 0


def test_versioned_benchmark_runs_actual_retrieval_stages() -> None:
    results = run_benchmark(Path("repofixer/docs/benchmarks/milestone2.json"))
    assert set(results) == {"bm25", "dense", "hybrid", "hybrid_reranked"}
    assert results["hybrid"].latency_ms >= 0


def test_chunk_ids_include_content_and_preserve_nonoverlapping_class_methods() -> None:
    parser = PythonAstParser()
    first = PythonChunker().chunk(parser.parse_source("class A:\n    def f(self):\n        return 1\n", "a.py"), "repo", "same")
    second = PythonChunker().chunk(parser.parse_source("class A:\n    def f(self):\n        return 2\n", "a.py"), "repo", "same")
    assert first[1].chunk_id != second[1].chunk_id
    assert "def f" not in first[0].content
    assert first[0].chunk_id != PythonChunker().chunk(parser.parse_source("class A:\n    def f(self):\n        return 1\n", "a.py"), "repo", "other")[0].chunk_id


def test_embedding_consent_secrets_cache_and_query_task() -> None:
    provider = _FakeEmbeddingProvider()
    with pytest.raises(EmbeddingPrivacyError):
        GeminiEmbeddingService(provider).embed_documents(["safe"])
    service = GeminiEmbeddingService(provider, allow_external_code_embedding=True, cache_size=1)
    with pytest.raises(EmbeddingPrivacyError, match="secret"):
        service.embed_documents(["token = 'synthetic-test-value'"])
    vector = service.embed_query("find cache")
    vector[0] = 999
    assert service.embed_query("find cache")[0] != 999
    with pytest.raises(ValueError): GeminiEmbeddingService(provider, batch_size=0)
    secret_chunk = _chunks()[0].model_copy(update={"content": "password = 'not-for-provider'"})
    selection = select_embeddable_documents((_chunks()[1], secret_chunk))
    assert selection.eligible == (_chunks()[1],)
    assert selection.skipped[0].chunk_id == secret_chunk.chunk_id
    assert "not-for-provider" not in repr(selection)


class _QueryEmbedder:
    def embed_query(self, query: str) -> list[float]: return [0.0, 1.0]


def test_integrated_hybrid_failure_policy_and_isolation() -> None:
    chunks = _chunks(); lexical = BM25Index(); lexical.rebuild(chunks)
    dense = MemoryVectorStore(dimensions=2); dense.upsert(chunks, ([1.0, 0.0], [0.5, 0.5], [0.0, 1.0]))
    response = HybridRetrievalService(_QueryEmbedder(), dense, lexical).retrieve("repair_cache", "repo", "commit")
    assert response.hits and not response.failures
    class Broken:
        def search(self, *args, **kwargs): raise RuntimeError("unavailable")
    degraded = HybridRetrievalService(_QueryEmbedder(), Broken(), lexical).retrieve("repair_cache", "repo", "commit")
    assert degraded.degraded and degraded.failures == ("dense",)
    with pytest.raises(RetrievalError): HybridRetrievalService(_QueryEmbedder(), Broken(), Broken()).retrieve("x", "repo", "commit")


def test_retrieval_isolation_rrf_ties_and_reranking_order() -> None:
    chunks = _chunks()
    same_score = tuple(RetrievalHit(chunk=chunk, score=1.0, source="lexical", rank=1, source_scores={}) for chunk in chunks[:2])
    fused = reciprocal_rank_fusion(same_score, top_k=2)
    assert [hit.chunk.chunk_id for hit in fused] == sorted(hit.chunk.chunk_id for hit in same_score)
    lexical = BM25Index(); lexical.rebuild(chunks)
    dense = MemoryVectorStore(dimensions=2); dense.upsert(chunks, ([1.0, 0.0], [0.5, 0.5], [0.0, 1.0]))
    assert not dense.search([0.0, 1.0], "other-repo", "commit")
    assert not lexical.search("cache", "repo", "other-commit")
    hits = (RetrievalHit(chunk=chunks[0], score=1.0, source="hybrid", rank=1, source_scores={}), RetrievalHit(chunk=chunks[2], score=0.1, source="hybrid", rank=2, source_scores={}))
    assert HeuristicReranker().rerank("repair_cache", hits)[0].chunk.symbol_name == "repair_cache"
