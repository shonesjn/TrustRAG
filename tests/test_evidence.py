"""Tests for Milestone 6: Evidence sufficiency and contradiction detection."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.evidence import (
    ConsistencyAnalyzer,
    EvidenceSufficiencyEvaluator,
    NLIScore,
)
from app.ingestion.chunker import Chunk
from app.retrieval.models import RetrievedChunk


class _RuleBasedNLI:
    """Deterministic NLI stub for fast unit testing of consistency & sufficiency."""

    def predict_batch(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
        scores: list[NLIScore] = []
        for premise, hypothesis in pairs:
            p = premise.lower()
            h = hypothesis.lower()
            # Contradictory accuracy numbers
            if ("95.6%" in p and "92.4%" in h) or ("92.4%" in p and "95.6%" in h):
                scores.append(NLIScore(entailment=0.05, contradiction=0.92, neutral=0.03, label="contradiction"))
            # Strong entailment when key claim appears in premise
            elif "adaptive" in p and "adaptive" in h:
                scores.append(NLIScore(entailment=0.88, contradiction=0.02, neutral=0.10, label="entailment"))
            elif "95.6%" in p and "95.6%" in h:
                scores.append(NLIScore(entailment=0.85, contradiction=0.03, neutral=0.12, label="entailment"))
            else:
                scores.append(NLIScore(entailment=0.10, contradiction=0.05, neutral=0.85, label="neutral"))
        return scores


def _make_hit(cid: str, text: str, score: float = 1.0) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=cid,
        text=text,
        document_name="paper.pdf",
        page_number=1,
        chunk_index=1,
        page_chunk_index=1,
        char_count=len(text),
        strategy="hybrid_reranked",
    )
    return RetrievedChunk(chunk=chunk, score=score, retriever="hybrid_reranked", rank=1)


def test_consistency_detects_contradicting_passages() -> None:
    analyzer = ConsistencyAnalyzer(nli_checker=_RuleBasedNLI(), contradiction_threshold=0.50)
    hits = [
        _make_hit("c1", "The system achieved 95.6% accuracy on the test split."),
        _make_hit("c2", "The system achieved 92.4% accuracy on the test split."),
    ]
    report = analyzer.analyze(hits)
    assert report.has_contradiction is True
    assert report.max_contradiction >= 0.90
    assert report.consistency_score <= 0.10
    assert len(report.contradiction_pairs) == 1


def test_sufficiency_identifies_sufficient_contradictory_and_insufficient() -> None:
    evaluator = EvidenceSufficiencyEvaluator(nli_checker=_RuleBasedNLI())

    # 1. Sufficient
    sufficient = evaluator.evaluate(
        "ASET is an adaptive RL scheduler.",
        [_make_hit("c1", "ASET is an adaptive algorithm based on Reinforcement Learning.")],
    )
    assert sufficient.status == "sufficient"
    assert sufficient.support_score >= 0.85

    # 2. Contradictory (conflicting passages)
    contradictory = evaluator.evaluate(
        "The system achieved 95.6% accuracy.",
        [
            _make_hit("c1", "The system achieved 95.6% accuracy."),
            _make_hit("c2", "The system achieved 92.4% accuracy."),
        ],
    )
    assert contradictory.status == "contradictory"
    assert contradictory.contradiction_score >= 0.90

    # 3. Insufficient (neutral passages)
    insufficient = evaluator.evaluate(
        "What is the quantum encryption key size?",
        [_make_hit("c3", "Edge nodes process video streams at 30 FPS.")],
    )
    assert insufficient.status == "insufficient"
    assert insufficient.neutral_score >= 0.80

    # 4. Empty retrieval
    empty = evaluator.evaluate("Any question", [])
    assert empty.status == "insufficient"
    assert empty.support_score == 0.0
