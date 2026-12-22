"""Adaptive decision engine and end-to-end TrustRAG pipeline (Milestone 8)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Protocol

from app.confidence.feature_extractor import ConfidenceFeatures, FeatureExtractor
from app.evidence.sufficiency import EvidenceAssessment, EvidenceSufficiencyEvaluator
from app.generation.answer_generator import AnswerGenerator, SourceReference
from app.retrieval.models import RetrievedChunk

DecisionType = Literal["answer", "retrieve_again", "abstain", "conflict"]

_REFUSAL_RE = re.compile(
    r"\b(?:insufficient information|does not contain|not mentioned|cannot determine|cannot answer|no information|not provided)\b",
    re.IGNORECASE,
)


def is_refusal_text(text: str | None) -> bool:
    """Return True if the LLM output explicitly states it lacks enough information."""
    return bool(text and _REFUSAL_RE.search(text))


class _Retriever(Protocol):
    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 10,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        ...


class _ConfidenceScorer(Protocol):
    def predict_single(self, features: ConfidenceFeatures) -> float:
        ...


@dataclass(frozen=True)
class AdaptiveResult:
    """Complete output of the confidence-aware adaptive TrustRAG pipeline."""

    question: str
    decision: DecisionType
    answer: str
    confidence: float
    reason: str
    retrieval_attempts: int
    model_name: str
    sources: list[SourceReference]
    evidence: EvidenceAssessment
    features: ConfidenceFeatures

    def to_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "decision": self.decision,
            "answer": self.answer,
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "retrieval_attempts": self.retrieval_attempts,
            "model_name": self.model_name,
            "sources": [s.to_dict() for s in self.sources],
            "evidence": self.evidence.to_dict(),
            "features": self.features.to_dict(),
        }


def _default_heuristic_confidence(features: ConfidenceFeatures) -> float:
    """Fallback multi-signal confidence score before a trained ML model is loaded."""
    raw = (
        0.45 * features.max_entailment
        + 0.20 * features.consistency_score
        + 0.15 * features.support_coverage_ratio
        + 0.10 * max(0.0, min(1.0, (features.top1_score + 2.0) / 8.0))
        + 0.10 * (1.0 - features.generation_uncertainty)
        - 0.35 * features.max_contradiction
    )
    return float(max(0.0, min(1.0, raw)))


class DecisionEngine:
    """Selects Answer, Retrieve Again, Abstain, or Conflict from evidence & confidence."""

    def __init__(
        self,
        answer_threshold: float = 0.65,
        retrieve_threshold: float = 0.35,
        max_retrieval_attempts: int = 2,
    ) -> None:
        if not (0.0 <= retrieve_threshold <= answer_threshold <= 1.0):
            raise ValueError("Must satisfy 0 <= retrieve_threshold <= answer_threshold <= 1.")
        self.answer_threshold = answer_threshold
        self.retrieve_threshold = retrieve_threshold
        self.max_retrieval_attempts = max_retrieval_attempts

    def decide(
        self,
        confidence: float,
        evidence: EvidenceAssessment,
        attempt: int = 1,
        is_refusal: bool = False,
    ) -> tuple[DecisionType, str]:
        """Choose the adaptive action for the current attempt."""
        if evidence.status == "contradictory" or evidence.consistency.has_contradiction:
            return (
                "conflict",
                "Retrieved passages contain conflicting claims; flagging conflict instead of guessing.",
            )
        if is_refusal:
            if attempt < self.max_retrieval_attempts and confidence >= self.retrieve_threshold:
                return (
                    "retrieve_again",
                    "LLM indicated insufficient context; expanding retrieval to verify.",
                )
            return (
                "abstain",
                "Generated response indicates insufficient context; abstaining instead of answering.",
            )
        if confidence >= self.answer_threshold and evidence.status == "sufficient":
            return (
                "answer",
                f"Confidence ({confidence:.2f}) >= {self.answer_threshold:.2f} with sufficient evidence.",
            )
        if confidence >= self.retrieve_threshold and attempt < self.max_retrieval_attempts:
            return (
                "retrieve_again",
                f"Confidence ({confidence:.2f}) is uncertain; expanding retrieval (attempt {attempt + 1}).",
            )
        if confidence >= self.answer_threshold:
            return (
                "answer",
                f"Confidence ({confidence:.2f}) >= {self.answer_threshold:.2f}.",
            )
        return (
            "abstain",
            f"Confidence ({confidence:.2f}) below threshold ({self.answer_threshold:.2f}); "
            "abstaining to avoid hallucination.",
        )


class TrustRAGPipeline:
    """End-to-end adaptive RAG pipeline combining retrieval, NLI, confidence, and decisions."""

    def __init__(
        self,
        retriever: _Retriever,
        generator: AnswerGenerator,
        evidence_evaluator: EvidenceSufficiencyEvaluator,
        feature_extractor: FeatureExtractor | None = None,
        confidence_model: _ConfidenceScorer | None = None,
        decision_engine: DecisionEngine | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.evidence_evaluator = evidence_evaluator
        self.feature_extractor = feature_extractor or FeatureExtractor()
        self.confidence_model = confidence_model
        self.decision_engine = decision_engine or DecisionEngine()

    def _score_confidence(self, features: ConfidenceFeatures) -> float:
        if self.confidence_model is not None:
            return self.confidence_model.predict_single(features)
        return _default_heuristic_confidence(features)

    def run(
        self,
        question: str,
        top_k: int = 3,
        candidate_k: int = 10,
        use_reranker: bool = True,
    ) -> AdaptiveResult:
        """Execute adaptive retrieval, evidence evaluation, confidence estimation, and decision."""
        attempt = 1
        current_top_k = top_k
        current_candidate_k = candidate_k

        while True:
            retrieved = self.retriever.search_hybrid(
                question,
                top_k=current_top_k,
                candidate_k=current_candidate_k,
                use_reranker=use_reranker,
            )
            rag_answer = self.generator.generate(question, retrieved)
            evidence = self.evidence_evaluator.evaluate(rag_answer.answer, retrieved)
            features = self.feature_extractor.extract(
                retrieved,
                evidence,
                answer_text=rag_answer.answer,
            )
            confidence = self._score_confidence(features)
            decision, reason = self.decision_engine.decide(
                confidence=confidence,
                evidence=evidence,
                attempt=attempt,
                is_refusal=is_refusal_text(rag_answer.answer),
            )

            if decision == "retrieve_again":
                attempt += 1
                current_top_k = min(top_k + 2, 10)
                current_candidate_k = min(candidate_k * 2, 40)
                continue

            if decision == "abstain":
                final_answer = (
                    "I cannot answer this reliably from the available documents "
                    f"(estimated confidence: {confidence:.2f})."
                )
            elif decision == "conflict":
                final_answer = (
                    "Conflicting evidence was detected across the retrieved passages. "
                    "Please review the flagged sources before relying on an answer.\n\n"
                    f"Draft summary: {rag_answer.answer}"
                )
            else:
                final_answer = rag_answer.answer

            return AdaptiveResult(
                question=question,
                decision=decision,
                answer=final_answer,
                confidence=confidence,
                reason=reason,
                retrieval_attempts=attempt,
                model_name=rag_answer.model_name,
                sources=rag_answer.sources,
                evidence=evidence,
                features=features,
            )
