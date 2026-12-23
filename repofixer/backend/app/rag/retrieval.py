"""Integrated, deterministic hybrid retrieval and degraded-mode policy."""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Protocol
from app.rag.models import RetrievalHit

class RetrievalError(RuntimeError): pass
class QueryEmbedder(Protocol):
    def embed_query(self, query: str) -> list[float]: ...
class DenseRetriever(Protocol):
    def search(self, vector: list[float], repository_id: str, commit_sha: str, top_k: int = 10) -> tuple[RetrievalHit, ...]: ...
class LexicalRetriever(Protocol):
    def search(self, query: str, repository_id: str, commit_sha: str, top_k: int = 10) -> tuple[RetrievalHit, ...]: ...

@dataclass(frozen=True, slots=True)
class RetrievalResponse:
    hits: tuple[RetrievalHit, ...]
    failures: tuple[str, ...]
    degraded: bool

def reciprocal_rank_fusion(*rankings: tuple[RetrievalHit, ...], k: int = 60, top_k: int = 10) -> tuple[RetrievalHit, ...]:
    if k <= 0 or top_k <= 0: raise ValueError("k and top_k must be positive")
    merged: dict[str, tuple[RetrievalHit, float, dict[str, float]]] = {}
    for ranking in rankings:
        for hit in ranking:
            old = merged.get(hit.chunk.chunk_id); scores = dict(old[2]) if old else {}
            scores[hit.source] = hit.score; scores[f"{hit.source}_rank"] = float(hit.rank)
            merged[hit.chunk.chunk_id] = (hit, (old[1] if old else 0.0) + 1 / (k + hit.rank), scores)
    ordered = sorted(merged.values(), key=lambda item: (-item[1], item[0].chunk.chunk_id))[:top_k]
    return tuple(RetrievalHit(chunk=hit.chunk, score=score, source="hybrid", rank=index, source_scores=scores) for index, (hit, score, scores) in enumerate(ordered, 1))

def _terms(text: str) -> set[str]:
    values: set[str] = set()
    for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text.lower()): values.add(token); values.update(part for part in token.split("_") if part)
    return values

class HeuristicReranker:
    """Deterministic lexical relevance signal; deliberately not a learned reranker."""
    def rerank(self, query: str, hits: tuple[RetrievalHit, ...], top_k: int = 5) -> tuple[RetrievalHit, ...]:
        query_terms = _terms(query); scored = []
        for hit in hits:
            fields = " ".join((hit.chunk.symbol_name, hit.chunk.path, hit.chunk.docstring or "", hit.chunk.content))
            bonus = len(query_terms & _terms(fields))
            scored.append((hit.score + bonus, hit))
        return tuple(RetrievalHit(chunk=hit.chunk, score=score, source="reranked", rank=index, source_scores={**hit.source_scores, "pre_rerank_rank": float(hit.rank), "rerank": score}) for index, (score, hit) in enumerate(sorted(scored, key=lambda item: (-item[0], item[1].chunk.chunk_id))[:top_k], 1))

def expand_parent_context(hits: tuple[RetrievalHit, ...], all_hits: tuple[RetrievalHit, ...], top_k: int = 8, max_chars: int = 24_000) -> tuple[RetrievalHit, ...]:
    if top_k <= 0 or max_chars < 0: raise ValueError("invalid context limit")
    by_identity = {(hit.chunk.repository_id, hit.chunk.commit_sha, hit.chunk.path, hit.chunk.symbol_name): hit for hit in all_hits}
    expanded = list(hits[:top_k]); seen = {hit.chunk.chunk_id for hit in expanded}; used = sum(len(hit.chunk.content) for hit in expanded)
    for hit in tuple(expanded):
        parent = hit.chunk.parent_symbol
        candidate = by_identity.get((hit.chunk.repository_id, hit.chunk.commit_sha, hit.chunk.path, parent)) if parent else None
        if candidate and candidate.chunk.chunk_id not in seen and len(expanded) < top_k and used + len(candidate.chunk.content) <= max_chars:
            expanded.append(candidate); seen.add(candidate.chunk.chunk_id); used += len(candidate.chunk.content)
    return tuple(expanded)

class HybridRetrievalService:
    """Runs both backends; a one-backend result is explicitly marked degraded."""
    def __init__(self, embedder: QueryEmbedder, dense: DenseRetriever, lexical: LexicalRetriever, *, reranker: HeuristicReranker | None = None, allow_degraded: bool = True, rrf_k: int = 60, context_chars: int = 24_000) -> None:
        self._embedder, self._dense, self._lexical = embedder, dense, lexical; self._reranker = reranker or HeuristicReranker(); self._allow_degraded = allow_degraded; self._rrf_k = rrf_k; self._context_chars = context_chars
    def retrieve(self, query: str, repository_id: str, commit_sha: str, top_k: int = 5, rerank: bool = True) -> RetrievalResponse:
        if not query.strip() or not repository_id or not commit_sha or top_k <= 0: raise ValueError("query, repository_id, commit_sha, and positive top_k are required")
        failures: list[str] = []; dense_hits: tuple[RetrievalHit, ...] = (); lexical_hits: tuple[RetrievalHit, ...] = ()
        try: dense_hits = self._dense.search(self._embedder.embed_query(query), repository_id, commit_sha, top_k)
        except Exception: failures.append("dense")
        try: lexical_hits = self._lexical.search(query, repository_id, commit_sha, top_k)
        except Exception: failures.append("lexical")
        if len(failures) == 2: raise RetrievalError("all retrieval backends failed")
        if failures and not self._allow_degraded: raise RetrievalError("degraded retrieval is disabled")
        fused = reciprocal_rank_fusion(dense_hits, lexical_hits, k=self._rrf_k, top_k=max(top_k * 2, top_k))
        selected = self._reranker.rerank(query, fused, top_k=top_k) if rerank else fused[:top_k]
        return RetrievalResponse(hits=expand_parent_context(selected, fused, top_k=top_k, max_chars=self._context_chars), failures=tuple(failures), degraded=bool(failures))
