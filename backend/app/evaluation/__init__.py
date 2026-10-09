"""Evaluation metrics package for TrustRAG."""

from app.evaluation.experiment_runner import run_m9_experiments
from app.evaluation.metrics import (
    QueryEvaluationCase,
    evaluate_retrieval,
    mrr,
    ndcg_at_k,
    recall_at_k,
)
from app.evaluation.risk_coverage import (
    AbstentionReport,
    abstention_metrics,
    answer_f1,
    aurc,
    risk_coverage_curve,
)

__all__ = [
    "AbstentionReport",
    "QueryEvaluationCase",
    "abstention_metrics",
    "answer_f1",
    "aurc",
    "evaluate_retrieval",
    "mrr",
    "ndcg_at_k",
    "recall_at_k",
    "risk_coverage_curve",
    "run_m9_experiments",
]
