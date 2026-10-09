"""Tests for Milestone 8 (DecisionEngine/Pipeline) and Milestone 9 (Risk-Coverage)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.confidence import DecisionEngine, TrustRAGPipeline
from app.evaluation import abstention_metrics, answer_f1, aurc, risk_coverage_curve
from app.evidence import (
    ConsistencyReport,
    EvidenceAssessment,
    EvidenceSufficiencyEvaluator,
    NLIScore,
)
from app.generation import AnswerGenerator
from app.ingestion.chunker import Chunk
from app.retrieval.models import RetrievedChunk


def _evidence(status: str, support: float, contra: float, has_conflict: bool = False) -> EvidenceAssessment:
    return EvidenceAssessment(
        status=status,  # type: ignore[arg-type]
        support_score=support,
        mean_entailment=support,
        contradiction_score=contra,
        neutral_score=max(0.0, 1.0 - support - contra),
        coverage_ratio=1.0 if status == "sufficient" else 0.0,
        consistency=ConsistencyReport(
            consistency_score=1.0 - contra,
            max_contradiction=contra,
            mean_entailment=support,
            has_contradiction=has_conflict,
            contradiction_pairs=[],
        ),
        passage_scores=[NLIScore(support, contra, max(0.0, 1.0 - support - contra), "entailment")],
    )


def test_decision_engine_all_four_outcomes() -> None:
    engine = DecisionEngine(answer_threshold=0.65, retrieve_threshold=0.35, max_retrieval_attempts=2)

    d1, _ = engine.decide(0.85, _evidence("sufficient", 0.9, 0.02), attempt=1)
    assert d1 == "answer"

    d2, _ = engine.decide(0.50, _evidence("insufficient", 0.4, 0.05), attempt=1)
    assert d2 == "retrieve_again"

    d3, _ = engine.decide(0.50, _evidence("insufficient", 0.4, 0.05), attempt=2)
    assert d3 == "abstain"

    d4, _ = engine.decide(0.20, _evidence("insufficient", 0.1, 0.05), attempt=1)
    assert d4 == "abstain"

    d5, _ = engine.decide(0.80, _evidence("contradictory", 0.7, 0.9, has_conflict=True), attempt=1)
    assert d5 == "conflict"


def test_pipeline_performs_adaptive_second_retrieval() -> None:
    class _ExpandingRetriever:
        def __init__(self) -> None:
            self.calls = 0

        def search_hybrid(self, query: str, top_k: int = 3, candidate_k: int = 10, use_reranker: bool = True):
            self.calls += 1
            text = (
                "Weak unrelated snippet."
                if self.calls == 1
                else "ASET is an adaptive RL scheduler for edge inference."
            )
            chunk = Chunk(
                chunk_id=f"c{self.calls}",
                text=text,
                document_name="p.pdf",
                page_number=1,
                chunk_index=self.calls,
                page_chunk_index=1,
                char_count=len(text),
                strategy="recursive",
            )
            return [RetrievedChunk(chunk=chunk, score=3.0 if self.calls == 2 else 0.1, retriever="hybrid_reranked", rank=1)]

    class _StubNLI:
        def predict_batch(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
            res = []
            for p, _ in pairs:
                if "adaptive rl scheduler" in p.lower():
                    res.append(NLIScore(0.92, 0.02, 0.06, "entailment"))
                else:
                    res.append(NLIScore(0.42, 0.05, 0.53, "neutral"))
            return res

    class _StubLLM:
        model_name = "stub-llm"

        def generate(self, prompt: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
            return "ASET is an adaptive RL scheduler [Source 1]."

    retriever = _ExpandingRetriever()
    pipeline = TrustRAGPipeline(
        retriever=retriever,
        generator=AnswerGenerator(_StubLLM()),
        evidence_evaluator=EvidenceSufficiencyEvaluator(_StubNLI()),
        decision_engine=DecisionEngine(answer_threshold=0.65, retrieve_threshold=0.35, max_retrieval_attempts=2),
    )

    result = pipeline.run("What is ASET?")
    assert result.retrieval_attempts == 2
    assert result.decision == "answer"
    assert result.confidence >= 0.65


def test_risk_coverage_aurc_and_abstention_metrics() -> None:
    y_ans = np.array([1, 1, 0, 0])
    abstained = np.array([False, False, True, False])
    rep = abstention_metrics(y_ans, abstained)
    assert rep.precision == pytest.approx(1.0)
    assert rep.recall == pytest.approx(0.5)

    correct = np.array([1, 1, 1, 0])
    conf = np.array([0.95, 0.85, 0.70, 0.20])
    cov, risk, _ = risk_coverage_curve(correct, conf)
    assert cov[-1] == pytest.approx(1.0)
    assert risk[0] == pytest.approx(0.0)
    assert aurc(cov, risk) < 0.15
    assert answer_f1("adaptive RL scheduler", "adaptive RL scheduler") == pytest.approx(1.0)
