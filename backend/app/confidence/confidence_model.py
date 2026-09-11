"""Machine-learning confidence estimators (Logistic Regression, Random Forest, XGBoost)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.confidence.feature_extractor import ConfidenceFeatures

ModelType = Literal["logistic_regression", "random_forest", "xgboost"]


def _build_estimator(model_type: ModelType, random_state: int = 42):
    if model_type == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        )
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=6,
            random_state=random_state,
        )
    if model_type == "xgboost":
        return XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            eval_metric="logloss",
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model_type: {model_type}")


class ConfidenceEstimator:
    """Predicts answerability probability P(answerable | features)."""

    def __init__(
        self,
        model_type: ModelType = "logistic_regression",
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.random_state = random_state
        self.model = _build_estimator(model_type, random_state=random_state)
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> ConfidenceEstimator:
        """Train the confidence estimator on feature matrix X and binary labels y."""
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return estimated P(answerable=1) for each row in X."""
        if not self.is_fitted:
            raise RuntimeError("ConfidenceEstimator must be fitted before calling predict_proba.")
        probs = self.model.predict_proba(X)[:, 1]
        return np.asarray(probs, dtype=np.float32)

    def predict_single(self, features: ConfidenceFeatures) -> float:
        """Predict answerability confidence in [0, 1] for one query."""
        vec = features.to_vector().reshape(1, -1)
        return float(self.predict_proba(vec)[0])

    def save(self, path: str | Path) -> None:
        """Persist trained estimator to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> ConfidenceEstimator:
        """Load a previously saved ConfidenceEstimator."""
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected ConfidenceEstimator, got {type(obj).__name__}")
        return obj
