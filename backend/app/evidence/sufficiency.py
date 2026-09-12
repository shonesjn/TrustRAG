"""Evidence sufficiency and claim-support evaluation using NLI and consistency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from app.evidence.consistency import ConsistencyAnalyzer, ConsistencyReport
from app.evidence.nli_checker import NLIScore
from app.retrieval.models import RetrievedChunk

EvidenceStatus = Literal["sufficient", "contradictory", "insufficient"]


class _NLIPredictor(Protocol):
    def predict_batch(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
        ...


@dataclass(frozen=True)
class EvidenceAssessment:
    """Combined claim-support and cross-passage consistency assessment."""

    status: EvidenceStatus
    support_score: float
    mean_entailment: float
    contradiction_score: float
    neutral_score: float
    coverage_ratio: float
    consistency: ConsistencyReport
    passage_scores: list[NLIScore]

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "support_score": self.support_score,
            "mean_entailment": self.mean_entailment,
            "contradiction_score": self.contradiction_score,
            "neutral_score": self.neutral_score,
            "coverage_ratio": self.coverage_ratio,
            "consistency": self.consistency.to_dict(),
            "passage_scores": [s.to_dict() for s in self.passage_scores],
        }


class EvidenceSufficiencyEvaluator:
    """Classifies retrieved evidence as sufficient, contradictory, or insufficient."""

    def __init__(
        self,
        nli_checker: _NLIPredictor,
        entailment_threshold: float = 0.55,
        contradiction_threshold: float = 0.50,
    ) -> None:
        self.nli_checker = nli_checker
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.consistency_analyzer = ConsistencyAnalyzer(
            nli_checker=nli_checker,
            contradiction_threshold=contradiction_threshold,
        )

    def evaluate(
        self,
        claim_or_answer: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> EvidenceAssessment:
        """Assess whether retrieved chunks sufficiently and consistently support a claim."""
        if not retrieved_chunks:
            empty_consistency = ConsistencyReport(
                consistency_score=0.0,
                max_contradiction=0.0,
                mean_entailment=0.0,
                has_contradiction=False,
                contradiction_pairs=[],
            )
            return EvidenceAssessment(
                status="insufficient",
                support_score=0.0,
                mean_entailment=0.0,
                contradiction_score=0.0,
                neutral_score=1.0,
                coverage_ratio=0.0,
                consistency=empty_consistency,
                passage_scores=[],
            )

        pairs = [(item.chunk.text, claim_or_answer) for item in retrieved_chunks]
        passage_scores = self.nli_checker.predict_batch(pairs)
        consistency = self.consistency_analyzer.analyze(retrieved_chunks)

        entailments = [s.entailment for s in passage_scores]
        contradictions = [s.contradiction for s in passage_scores]
        neutrals = [s.neutral for s in passage_scores]

        max_ent = max(entailments)
        mean_ent = sum(entailments) / len(entailments)
        max_claim_contra = max(contradictions)
        # Cross-passage conflict always makes evidence contradictory; a single
        # passage's contradiction against the claim is flagged when no passage
        # strongly entails the claim.
        if consistency.max_contradiction >= self.contradiction_threshold:
            overall_contra = consistency.max_contradiction
            status: EvidenceStatus = "contradictory"
        elif max_ent >= self.entailment_threshold:
            overall_contra = consistency.max_contradiction
            status = "sufficient"
        elif max_claim_contra >= self.contradiction_threshold:
            overall_contra = max_claim_contra
            status = "contradictory"
        else:
            overall_contra = max(max_claim_contra, consistency.max_contradiction)
            status = "insufficient"

        mean_neu = sum(neutrals) / len(neutrals)
        supporting = sum(1 for e in entailments if e >= self.entailment_threshold)
        coverage = supporting / len(passage_scores)

        return EvidenceAssessment(
            status=status,
            support_score=round(max_ent, 4),
            mean_entailment=round(mean_ent, 4),
            contradiction_score=round(overall_contra, 4),
            neutral_score=round(mean_neu, 4),
            coverage_ratio=round(coverage, 4),
            consistency=consistency,
            passage_scores=passage_scores,
        )
