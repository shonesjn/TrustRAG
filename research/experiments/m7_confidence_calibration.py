"""Milestone 7: Multi-Signal Confidence Estimation & Probability Calibration Benchmark.

Compares Logistic Regression, Random Forest, and XGBoost with Platt ('sigmoid')
and Isotonic calibration on held-out answerable vs. unanswerable queries.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.confidence import (
    CalibratedConfidenceModel,
    ModelType,
    compare_calibration,
)


def generate_benchmark_data(n: int = 600, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic multi-signal feature vectors with overlapping edge cases."""
    rng = np.random.default_rng(seed)
    n_pos = n // 2
    n_neg = n - n_pos

    pos = np.column_stack(
        [
            rng.normal(3.4, 1.4, n_pos),
            rng.normal(2.1, 1.1, n_pos),
            rng.uniform(0.3, 1.8, n_pos),
            rng.uniform(0.3, 2.6, n_pos),
            rng.uniform(0.10, 0.65, n_pos),
            rng.uniform(0.50, 0.96, n_pos),
            rng.uniform(0.38, 0.85, n_pos),
            rng.uniform(0.33, 1.00, n_pos),
            rng.uniform(0.04, 0.42, n_pos),
            rng.uniform(0.65, 1.00, n_pos),
            rng.uniform(0.00, 0.30, n_pos),
            rng.uniform(0.08, 0.40, n_pos),
        ]
    ).astype(np.float32)

    neg = np.column_stack(
        [
            rng.normal(-0.8, 1.6, n_neg),
            rng.normal(-2.2, 1.4, n_neg),
            rng.uniform(0.1, 0.9, n_neg),
            rng.uniform(0.0, 0.9, n_neg),
            rng.uniform(0.45, 1.00, n_neg),
            rng.uniform(0.03, 0.48, n_neg),
            rng.uniform(0.02, 0.35, n_neg),
            rng.uniform(0.00, 0.34, n_neg),
            rng.uniform(0.35, 0.92, n_neg),
            rng.uniform(0.15, 0.85, n_neg),
            rng.uniform(0.15, 0.90, n_neg),
            rng.uniform(0.38, 0.95, n_neg),
        ]
    ).astype(np.float32)

    X = np.vstack([pos, neg])
    y = np.concatenate([np.ones(n_pos, dtype=np.int32), np.zeros(n_neg, dtype=np.int32)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


def main() -> None:
    X, y = generate_benchmark_data(n=600, seed=42)
    split = 420
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print("TrustRAG M7: Held-Out Confidence & Calibration Comparison (n_test=180)")
    print("=" * 84)
    print(
        f"{'Model + Calibration':<30} {'Raw ECE':>9} {'Cal ECE':>9} "
        f"{'Raw Brier':>10} {'Cal Brier':>10} {'AUC':>7} {'Acc':>7}"
    )
    print("-" * 84)

    models: list[ModelType] = ["logistic_regression", "random_forest", "xgboost"]
    for model_type in models:
        for method in ("sigmoid", "isotonic"):
            cal = CalibratedConfidenceModel(
                model_type=model_type,
                method=method,  # type: ignore[arg-type]
                cv=3,
            )
            cal.fit(X_train, y_train)
            raw_p = cal.predict_raw_proba(X_test)
            cal_p = cal.predict_proba(X_test)
            summary = compare_calibration(y_test, raw_p, cal_p)
            label = f"{model_type} ({method})"
            print(
                f"{label:<30} "
                f"{summary.raw_ece:>9.4f} "
                f"{summary.calibrated_ece:>9.4f} "
                f"{summary.raw_brier:>10.4f} "
                f"{summary.calibrated_brier:>10.4f} "
                f"{summary.roc_auc:>7.4f} "
                f"{summary.accuracy:>7.4f}"
            )


if __name__ == "__main__":
    main()
