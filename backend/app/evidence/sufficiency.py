"""Evidence sufficiency and claim-support evaluation using NLI and consistency."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Protocol

from app.evidence.consistency import ConsistencyAnalyzer, ConsistencyReport
from app.evidence.nli_checker import NLIScore
from app.retrieval.models import RetrievedChunk

EvidenceStatus = Literal["sufficient", "contradictory", "insufficient"]
_SOURCE_TAG_RE = re.compile(r"\[Source\s+\d+\]", re.IGNORECASE)
_META_PREFIX_RE = re.compile(
    r"^(?:according to|based on)\s+(?:the\s+)?(?:provided\s+)?(?:context|passages?|documents?|text|sources?)[,:]?\s*",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+|;\s+|,\s+(?=(?:which|where|when|designed|that|maximizing|optimizing|satisfying|and)\b)"
)
_REFUSAL_RE = re.compile(
    r"\b(?:insufficient information|does not contain|not mentioned|cannot determine|cannot answer|no information|not provided)\b",
    re.IGNORECASE,
)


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
        contradiction_threshold: float = 0.65,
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

        clean_claim = _SOURCE_TAG_RE.sub("", claim_or_answer).strip()
        clean_claim = _META_PREFIX_RE.sub("", clean_claim).strip()
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean_claim) if len(s.strip()) > 12]
        if not sentences:
            sentences = [clean_claim or claim_or_answer]

        pairs = [(item.chunk.text, clean_claim or claim_or_answer) for item in retrieved_chunks]
        combined_top2 = "\n\n".join(item.chunk.text for item in retrieved_chunks[:2])
        passage_scores = self.nli_checker.predict_batch(pairs)
        combined_score = self.nli_checker.predict_batch([(combined_top2, clean_claim or claim_or_answer)])[0]
        consistency = self.consistency_analyzer.analyze(retrieved_chunks)

        # Verify claim sentences against full chunks, individual premise sentences,
        # and concise 2-passage pairs (for multi-hop claims spanning two chunks).
        premise_units: list[str] = [item.chunk.text for item in retrieved_chunks]
        premise_units.append(combined_top2)
        for i in range(len(retrieved_chunks)):
            for j in range(i + 1, len(retrieved_chunks)):
                pair_ctx = (
                    retrieved_chunks[i].chunk.text[:450].strip()
                    + " "
                    + retrieved_chunks[j].chunk.text[:450].strip()
                )
                premise_units.append(pair_ctx)
        for item in retrieved_chunks:
            for p_sent in _SENTENCE_SPLIT_RE.split(item.chunk.text.replace("\n", " ")):
                p_clean = p_sent.strip()
                if len(p_clean) > 20:
                    premise_units.append(p_clean)

        sent_pairs = [
            (prem, sent)
            for sent in sentences
            for prem in premise_units
        ]
        sent_scores = self.nli_checker.predict_batch(sent_pairs)
        n_prem = len(premise_units)
        per_sent_max_ent = [
            max(sent_scores[s_idx * n_prem + p_idx].entailment for p_idx in range(n_prem))
            for s_idx in range(len(sentences))
        ]
        entailments = [s.entailment for s in passage_scores]
        max_ent = max(
            combined_score.entailment,
            max(entailments),
            sum(per_sent_max_ent) / len(per_sent_max_ent),
        )
        mean_ent = max(
            combined_score.entailment,
            sum(per_sent_max_ent) / len(per_sent_max_ent),
        )
        supporting = sum(1 for e in per_sent_max_ent if e >= self.entailment_threshold)
        coverage = max(
            1.0 if combined_score.entailment >= self.entailment_threshold else 0.0,
            supporting / len(sentences),
        )

        contradictions = [s.contradiction for s in passage_scores]
        neutrals = [s.neutral for s in passage_scores]
        max_claim_contra = max(contradictions)
        is_refusal = bool(_REFUSAL_RE.search(clean_claim))
        # Cross-passage conflict always makes evidence contradictory; for a refusal
        # response, do not treat claim-vs-chunk mismatch as a passage conflict.
        if consistency.max_contradiction >= self.contradiction_threshold:
            overall_contra = consistency.max_contradiction
            status: EvidenceStatus = "contradictory"
        elif is_refusal:
            overall_contra = consistency.max_contradiction
            status = "insufficient"
        elif max_ent >= self.entailment_threshold:
            overall_contra = consistency.max_contradiction
            status = "sufficient"
        elif max_claim_contra >= 0.85 and max_ent < 0.25:
            overall_contra = max_claim_contra
            status = "contradictory"
        else:
            overall_contra = consistency.max_contradiction
            status = "insufficient"

        mean_neu = sum(neutrals) / len(neutrals)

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
