"""Retrieval evaluation metrics: Recall@K, MRR, and nDCG@K."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from app.retrieval.models import RetrievedChunk


@dataclass(frozen=True)
class QueryEvaluationCase:
    """A labeled retrieval test case with ground-truth relevant chunk IDs."""

    query: str
    relevant_ids: set[str]


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Fraction of relevant items found in the top-k retrieved results."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & relevant_ids) / len(relevant_ids)


def mrr(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
) -> float:
    """Reciprocal rank of the first relevant item (0.0 if none found)."""
    if not relevant_ids:
        return 0.0
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain @ K using binary relevance."""
    if not relevant_ids or k <= 0:
        return 0.0

    dcg = 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(
    cases: Sequence[QueryEvaluationCase],
    retriever_fn: Callable[[str, int], list[RetrievedChunk]],
    k: int = 3,
) -> dict[str, float]:
    """Compute mean Recall@K, MRR, and nDCG@K across a list of query cases."""
    if not cases:
        return {f"recall@{k}": 0.0, "mrr": 0.0, f"ndcg@{k}": 0.0}

    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []

    for case in cases:
        hits = retriever_fn(case.query, k)
        retrieved_ids = [hit.chunk.chunk_id for hit in hits]
        recalls.append(recall_at_k(retrieved_ids, case.relevant_ids, k))
        mrrs.append(mrr(retrieved_ids, case.relevant_ids))
        ndcgs.append(ndcg_at_k(retrieved_ids, case.relevant_ids, k))

    n = len(cases)
    return {
        f"recall@{k}": sum(recalls) / n,
        "mrr": sum(mrrs) / n,
        f"ndcg@{k}": sum(ndcgs) / n,
    }
