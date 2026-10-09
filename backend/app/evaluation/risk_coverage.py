"""Risk-coverage analysis, AURC, abstention metrics, and token-level answer F1."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class AbstentionReport:
    """Precision, recall, and F1 for identifying unanswerable / conflicting queries."""

    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _normalize_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def answer_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level SQuAD-style F1 between prediction and ground truth."""
    pred_tokens = _normalize_tokens(prediction)
    gold_tokens = _normalize_tokens(ground_truth)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return float((2 * precision * recall) / (precision + recall))


def abstention_metrics(
    is_answerable: np.ndarray,
    abstained: np.ndarray,
) -> AbstentionReport:
    """Evaluate abstention precision/recall where positive class = unanswerable (0)."""
    y_unanswerable = (np.asarray(is_answerable, dtype=np.int32) == 0)
    y_abstain = np.asarray(abstained, dtype=bool)

    tp = int(np.sum(y_unanswerable & y_abstain))
    fp = int(np.sum((~y_unanswerable) & y_abstain))
    fn = int(np.sum(y_unanswerable & (~y_abstain)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return AbstentionReport(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
    )


def risk_coverage_curve(
    is_correct: np.ndarray,
    confidences: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute selective prediction risk-coverage curve sorted by descending confidence."""
    corr = np.asarray(is_correct, dtype=np.float64)
    conf = np.asarray(confidences, dtype=np.float64)
    if len(corr) == 0:
        return np.array([0.0]), np.array([0.0]), np.array([1.0])

    order = np.argsort(-conf, kind="mergesort")
    sorted_corr = corr[order]
    sorted_conf = conf[order]

    n = len(sorted_corr)
    cum_correct = np.cumsum(sorted_corr)
    counts = np.arange(1, n + 1, dtype=np.float64)

    coverages = counts / n
    risks = 1.0 - (cum_correct / counts)
    return coverages, risks, sorted_conf


def aurc(coverages: np.ndarray, risks: np.ndarray) -> float:
    """Area Under the Risk-Coverage Curve (lower is better)."""
    if len(coverages) < 2:
        return float(risks[0]) if len(risks) else 0.0
    return float(np.trapezoid(risks, coverages))
