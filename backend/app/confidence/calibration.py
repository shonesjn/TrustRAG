"""Probability calibration and calibration metrics (ECE and Brier score)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from app.confidence.confidence_model import ConfidenceEstimator, ModelType
from app.confidence.feature_extractor import ConfidenceFeatures

CalibrationMethod = Literal["sigmoid", "isotonic"]


@dataclass(frozen=True)
class CalibrationSummary:
    """Comparison of raw vs. calibrated confidence probabilities."""

    raw_ece: float
    calibrated_ece: float
    raw_brier: float
    calibrated_brier: float
    roc_auc: float
    accuracy: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over uniformly spaced probability bins."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_t) == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(y_t[mask]))
        bin_conf = float(np.mean(y_p[mask]))
        ece += (count / n) * abs(bin_acc - bin_conf)

    return float(ece)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier score (mean squared error of predicted probabilities)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_t) == 0:
        return 0.0
    return float(brier_score_loss(y_t, y_p))


def compare_calibration(
    y_true: np.ndarray,
    raw_probs: np.ndarray,
    calibrated_probs: np.ndarray,
) -> CalibrationSummary:
    """Evaluate ECE, Brier score, ROC-AUC, and accuracy for raw vs. calibrated probabilities."""
    y_t = np.asarray(y_true, dtype=np.int32)
    cal_p = np.asarray(calibrated_probs, dtype=np.float64)
    preds = (cal_p >= 0.5).astype(np.int32)
    auc = float(roc_auc_score(y_t, cal_p)) if len(np.unique(y_t)) > 1 else 0.5

    return CalibrationSummary(
        raw_ece=round(expected_calibration_error(y_t, raw_probs), 4),
        calibrated_ece=round(expected_calibration_error(y_t, cal_p), 4),
        raw_brier=round(brier_score(y_t, raw_probs), 4),
        calibrated_brier=round(brier_score(y_t, cal_p), 4),
        roc_auc=round(auc, 4),
        accuracy=round(float(accuracy_score(y_t, preds)), 4),
    )


class CalibratedConfidenceModel:
    """Wraps a ConfidenceEstimator with Platt scaling ('sigmoid') or isotonic calibration."""

    def __init__(
        self,
        model_type: ModelType = "random_forest",
        method: CalibrationMethod = "sigmoid",
        cv: int = 3,
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.method = method
        self.cv = cv
        self.random_state = random_state
        self.raw_estimator = ConfidenceEstimator(model_type=model_type, random_state=random_state)
        self.calibrator: CalibratedClassifierCV | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> CalibratedConfidenceModel:
        """Fit both the raw estimator (for comparison) and the CV-calibrated model."""
        self.raw_estimator.fit(X, y)
        base = ConfidenceEstimator(model_type=self.model_type, random_state=self.random_state).model
        self.calibrator = CalibratedClassifierCV(estimator=base, method=self.method, cv=self.cv)
        self.calibrator.fit(X, y)
        return self

    def predict_raw_proba(self, X: np.ndarray) -> np.ndarray:
        return self.raw_estimator.predict_proba(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.calibrator is None:
            raise RuntimeError("CalibratedConfidenceModel must be fitted first.")
        return np.asarray(self.calibrator.predict_proba(X)[:, 1], dtype=np.float32)

    def predict_single(self, features: ConfidenceFeatures) -> float:
        vec = features.to_vector().reshape(1, -1)
        return float(self.predict_proba(vec)[0])
