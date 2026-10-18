"""Confidence estimation and probability calibration package for TrustRAG."""

from app.confidence.calibration import (
    CalibratedConfidenceModel,
    CalibrationSummary,
    brier_score,
    compare_calibration,
    expected_calibration_error,
)
from app.confidence.confidence_model import ConfidenceEstimator, ModelType
from app.confidence.decision_engine import (
    AdaptiveResult,
    DecisionEngine,
    DecisionType,
    TrustRAGPipeline,
)
from app.confidence.feature_extractor import (
    FEATURE_NAMES,
    ConfidenceFeatures,
    FeatureExtractor,
)

__all__ = [
    "AdaptiveResult",
    "CalibratedConfidenceModel",
    "CalibrationSummary",
    "ConfidenceEstimator",
    "ConfidenceFeatures",
    "DecisionEngine",
    "DecisionType",
    "FEATURE_NAMES",
    "FeatureExtractor",
    "ModelType",
    "TrustRAGPipeline",
    "brier_score",
    "compare_calibration",
    "expected_calibration_error",
]
