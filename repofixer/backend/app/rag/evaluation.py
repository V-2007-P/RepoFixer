"""Deterministic retrieval metrics for versioned, offline benchmark fixtures."""
from __future__ import annotations

import time
from dataclasses import dataclass
from math import log2


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    latency_ms: float


def evaluate_rankings(rankings: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...], k: int = 5) -> RetrievalMetrics:
    """Evaluate ``(query_id, expected_ids, returned_ids)`` tuples without services."""
    if k <= 0:
        raise ValueError("k must be positive")
    started = time.perf_counter()
    recalls: list[float] = []
    precisions: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    for _query_id, expected, returned in rankings:
        relevant = set(expected)
        selected = tuple(dict.fromkeys(returned))[:k]
        hits = [item in relevant for item in selected]
        recalls.append(sum(hits) / len(relevant) if relevant else 1.0)
        precisions.append(sum(hits) / k)
        reciprocal_ranks.append(next((1 / index for index, hit in enumerate(hits, 1) if hit), 0.0))
        dcg = sum(1 / log2(index + 1) for index, hit in enumerate(hits, 1) if hit)
        ideal = sum(1 / log2(index + 1) for index in range(1, min(k, len(relevant)) + 1))
        ndcgs.append(dcg / ideal if ideal else 1.0)
    count = len(rankings)
    if not count:
        raise ValueError("at least one ranking is required")
    return RetrievalMetrics(sum(recalls) / count, sum(precisions) / count, sum(reciprocal_ranks) / count, sum(ndcgs) / count, (time.perf_counter() - started) * 1000)
