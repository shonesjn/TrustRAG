"""Multi-signal feature extraction for answerability confidence estimation."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

import numpy as np

from app.evidence.sufficiency import EvidenceAssessment
from app.retrieval.models import RetrievedChunk

FEATURE_NAMES: tuple[str, ...] = (
    # 1. Retrieval quality
    "top1_score",
    "topk_mean_score",
    "score_std",
    # 2. Score distribution
    "top1_top2_margin",
    "score_entropy",
    # 3. Evidence support (NLI)
    "max_entailment",
    "mean_entailment",
    "support_coverage_ratio",
    "mean_neutral",
    # 4. Passage consistency
    "consistency_score",
    "max_contradiction",
    # 5. Generation uncertainty
    "generation_uncertainty",
)

_HEDGE_PATTERNS = (
    r"\bnot sure\b",
    r"\buncertain\b",
    r"\bunclear\b",
    r"\bpossibly\b",
    r"\bmight\b",
    r"\bmay not\b",
    r"\binsufficient\b",
    r"\bcannot determine\b",
    r"\bdoes not contain\b",
    r"\bno evidence\b",
)
_HEDGE_RE = re.compile("|".join(_HEDGE_PATTERNS), re.IGNORECASE)


@dataclass(frozen=True)
class ConfidenceFeatures:
    """Numerical feature vector summarizing retrieval, NLI, consistency, and uncertainty."""

    top1_score: float
    topk_mean_score: float
    score_std: float
    top1_top2_margin: float
    score_entropy: float
    max_entailment: float
    mean_entailment: float
    support_coverage_ratio: float
    mean_neutral: float
    consistency_score: float
    max_contradiction: float
    generation_uncertainty: float

    def to_vector(self) -> np.ndarray:
        """Return ordered 1D float32 feature array matching FEATURE_NAMES."""
        return np.array([getattr(self, name) for name in FEATURE_NAMES], dtype=np.float32)

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


def _softmax_entropy(scores: list[float]) -> float:
    if len(scores) <= 1:
        return 0.0
    max_s = max(scores)
    exps = [math.exp(s - max_s) for s in scores]
    total = sum(exps) or 1.0
    probs = [e / total for e in exps]
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    return entropy / math.log(len(scores))  # normalized to [0, 1]


def _estimate_generation_uncertainty(answer_text: str | None) -> float:
    """Heuristic lexical uncertainty in [0, 1] when token logprobs are unavailable."""
    if not answer_text or not answer_text.strip():
        return 1.0
    hedges = len(_HEDGE_RE.findall(answer_text))
    has_citation = bool(re.search(r"\[Source\s+\d+\]", answer_text))
    uncertainty = 0.15 + min(0.6, hedges * 0.25) + (0.0 if has_citation else 0.20)
    return float(max(0.0, min(1.0, uncertainty)))


class FeatureExtractor:
    """Extracts multi-signal confidence features from retrieval + NLI + generation outputs."""

    def extract(
        self,
        retrieved_chunks: list[RetrievedChunk],
        evidence: EvidenceAssessment,
        answer_text: str | None = None,
        token_uncertainty: float | None = None,
    ) -> ConfidenceFeatures:
        scores = [float(hit.score) for hit in retrieved_chunks]
        if scores:
            arr = np.asarray(scores, dtype=np.float32)
            top1 = float(arr[0])
            mean_s = float(np.mean(arr))
            std_s = float(np.std(arr))
            margin = float(arr[0] - arr[1]) if len(arr) > 1 else float(arr[0])
            entropy = _softmax_entropy(scores)
        else:
            top1 = mean_s = std_s = margin = 0.0
            entropy = 1.0

        gen_unc = (
            float(max(0.0, min(1.0, token_uncertainty)))
            if token_uncertainty is not None
            else _estimate_generation_uncertainty(answer_text)
        )

        return ConfidenceFeatures(
            top1_score=round(top1, 4),
            topk_mean_score=round(mean_s, 4),
            score_std=round(std_s, 4),
            top1_top2_margin=round(margin, 4),
            score_entropy=round(entropy, 4),
            max_entailment=evidence.support_score,
            mean_entailment=evidence.mean_entailment,
            support_coverage_ratio=evidence.coverage_ratio,
            mean_neutral=evidence.neutral_score,
            consistency_score=evidence.consistency.consistency_score,
            max_contradiction=evidence.contradiction_score,
            generation_uncertainty=round(gen_unc, 4),
        )
