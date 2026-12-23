"""Versioned offline benchmark that runs the real retrieval components."""
from __future__ import annotations
import json, time
from pathlib import Path
from app.rag.evaluation import RetrievalMetrics, evaluate_rankings
from app.rag.lexical import BM25Index
from app.rag.models import CodeChunk
from app.rag.retrieval import HybridRetrievalService
from app.rag.vector_store import MemoryVectorStore

class _FixtureEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None: self._vectors = vectors
    def embed_query(self, query: str) -> list[float]: return list(self._vectors[query])

def run_benchmark(fixture_path: Path, k: int = 5) -> dict[str, RetrievalMetrics]:
    """Run fixed-vector dense retrieval and actual BM25/hybrid/reranking locally."""
    fixture = json.loads(fixture_path.read_text(encoding="utf-8")); repository_id = "benchmark"; commit_sha = "fixture-v1"
    chunks = tuple(CodeChunk.build(repository_id=repository_id, commit_sha=commit_sha, path=item["path"], language="python", symbol_name=item["symbol"], symbol_type="function", parent_symbol=None, module_name=item["path"].replace("/", ".").removesuffix(".py"), line_start=1, line_end=item["content"].count("\n") + 1, content=item["content"], docstring=None) for item in fixture["documents"])
    vectors = tuple(item["vector"] for item in fixture["documents"]); dimensions = len(vectors[0])
    lexical = BM25Index(); lexical.rebuild(chunks)
    dense = MemoryVectorStore(dimensions); dense.upsert(chunks, vectors)
    query_vectors = {item["query"]: item["vector"] for item in fixture["queries"]}; service = HybridRetrievalService(_FixtureEmbedder(query_vectors), dense, lexical)
    strategies = {"bm25": lambda query: lexical.search(query, repository_id, commit_sha, k), "dense": lambda query: dense.search(query_vectors[query], repository_id, commit_sha, k), "hybrid": lambda query: service.retrieve(query, repository_id, commit_sha, k, rerank=False).hits, "hybrid_reranked": lambda query: service.retrieve(query, repository_id, commit_sha, k, rerank=True).hits}
    results: dict[str, RetrievalMetrics] = {}
    for name, retrieve in strategies.items():
        started = time.perf_counter(); rows = []
        for item in fixture["queries"]:
            hits = retrieve(item["query"]); rows.append((item["id"], tuple(item["relevant_symbols"]), tuple(hit.chunk.symbol_name for hit in hits)))
        measured = evaluate_rankings(tuple(rows), k); results[name] = RetrievalMetrics(measured.recall_at_k, measured.precision_at_k, measured.mrr, measured.ndcg_at_k, (time.perf_counter() - started) * 1000)
    return results
