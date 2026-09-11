"""Tests for Milestone 7: Multi-signal feature extraction, ML models, and calibration."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.confidence import (
    FEATURE_NAMES,
    CalibratedConfidenceModel,
    ConfidenceEstimator,
    FeatureExtractor,
    brier_score,
    compare_calibration,
    expected_calibration_error,
)
from app.evidence import ConsistencyReport, EvidenceAssessment, NLIScore
from app.ingestion.chunker import Chunk
from app.retrieval.models import RetrievedChunk


def _make_hit(cid: str, score: float) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=cid,
        text="Sample evidence text.",
        document_name="doc.pdf",
        page_number=1,
        chunk_index=1,
        page_chunk_index=1,
        char_count=21,
        strategy="recursive",
    )
    return RetrievedChunk(chunk=chunk, score=score, retriever="hybrid_reranked", rank=1)


def _make_synthetic_dataset(n: int = 240, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_pos = n // 2
    n_neg = n - n_pos

    # Answerable: high scores, high entailment, high consistency, low uncertainty
    pos = np.column_stack(
        [
            rng.normal(4.2, 0.8, n_pos),             # top1_score
            rng.normal(2.8, 0.6, n_pos),             # topk_mean_score
            rng.uniform(0.5, 1.5, n_pos),            # score_std
            rng.uniform(0.8, 2.5, n_pos),            # top1_top2_margin
            rng.uniform(0.1, 0.5, n_pos),            # score_entropy
            rng.uniform(0.65, 0.98, n_pos),          # max_entailment
            rng.uniform(0.50, 0.85, n_pos),          # mean_entailment
            rng.uniform(0.50, 1.00, n_pos),          # support_coverage_ratio
            rng.uniform(0.02, 0.30, n_pos),          # mean_neutral
            rng.uniform(0.75, 1.00, n_pos),          # consistency_score
            rng.uniform(0.00, 0.20, n_pos),          # max_contradiction
            rng.uniform(0.05, 0.30, n_pos),          # generation_uncertainty
        ]
    ).astype(np.float32)

    # Unanswerable: low/negative scores, low entailment, high neutral/contradiction, high uncertainty
    neg = np.column_stack(
        [
            rng.normal(-2.0, 1.2, n_neg),
            rng.normal(-3.5, 1.0, n_neg),
            rng.uniform(0.1, 0.6, n_neg),
            rng.uniform(0.0, 0.5, n_neg),
            rng.uniform(0.6, 1.0, n_neg),
            rng.uniform(0.02, 0.35, n_neg),
            rng.uniform(0.02, 0.25, n_neg),
            rng.uniform(0.00, 0.25, n_neg),
            rng.uniform(0.45, 0.90, n_neg),
            rng.uniform(0.20, 0.80, n_neg),
            rng.uniform(0.15, 0.85, n_neg),
            rng.uniform(0.45, 0.95, n_neg),
        ]
    ).astype(np.float32)

    X = np.vstack([pos, neg])
    y = np.concatenate([np.ones(n_pos, dtype=np.int32), np.zeros(n_neg, dtype=np.int32)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


def test_feature_extractor_produces_all_12_signals() -> None:
    extractor = FeatureExtractor()
    hits = [_make_hit("c1", 4.0), _make_hit("c2", 1.5), _make_hit("c3", 0.5)]
    evidence = EvidenceAssessment(
        status="sufficient",
        support_score=0.90,
        mean_entailment=0.72,
        contradiction_score=0.05,
        neutral_score=0.23,
        coverage_ratio=0.67,
        consistency=ConsistencyReport(
            consistency_score=0.95,
            max_contradiction=0.05,
            mean_entailment=0.60,
            has_contradiction=False,
            contradiction_pairs=[],
        ),
        passage_scores=[NLIScore(0.90, 0.05, 0.05, "entailment")],
    )
    feats = extractor.extract(hits, evidence, answer_text="ASET is an RL scheduler [Source 1].")
    vec = feats.to_vector()
    assert vec.shape == (len(FEATURE_NAMES),)
    assert feats.top1_top2_margin == pytest.approx(2.5)
    assert feats.max_entailment == pytest.approx(0.90)
    assert feats.consistency_score == pytest.approx(0.95)
    assert feats.generation_uncertainty < 0.3


@pytest.mark.parametrize("model_type", ["logistic_regression", "random_forest", "xgboost"])
def test_confidence_estimators_distinguish_answerable_from_unanswerable(
    model_type: str, tmp_path: Path
) -> None:
    X, y = _make_synthetic_dataset(n=200)
    X_train, X_test = X[:150], X[150:]
    y_train, y_test = y[:150], y[150:]

    clf = ConfidenceEstimator(model_type=model_type)  # type: ignore[arg-type]
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)
    acc = float(np.mean((probs >= 0.5).astype(int) == y_test))
    assert acc >= 0.90

    # Verify save/load round-trip
    model_file = tmp_path / f"{model_type}.pkl"
    clf.save(model_file)
    loaded = ConfidenceEstimator.load(model_file)
    np.testing.assert_allclose(loaded.predict_proba(X_test), probs)


def test_calibration_metrics_and_calibrated_model() -> None:
    X, y = _make_synthetic_dataset(n=240)
    X_train, X_test = X[:180], X[180:]
    y_train, y_test = y[:180], y[180:]

    cal = CalibratedConfidenceModel(model_type="random_forest", method="sigmoid", cv=3)
    cal.fit(X_train, y_train)
    raw_probs = cal.predict_raw_proba(X_test)
    cal_probs = cal.predict_proba(X_test)

    summary = compare_calibration(y_test, raw_probs, cal_probs)
    assert 0.0 <= summary.calibrated_ece <= 1.0
    assert 0.0 <= summary.calibrated_brier <= 0.25
    assert summary.roc_auc >= 0.95
    assert summary.accuracy >= 0.90
    assert expected_calibration_error(np.array([1, 0]), np.array([0.9, 0.1])) == pytest.approx(0.1)
    assert brier_score(np.array([1, 0]), np.array([1.0, 0.0])) == pytest.approx(0.0)
