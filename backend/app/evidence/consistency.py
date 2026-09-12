"""Cross-passage consistency analysis using pairwise NLI checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

from app.evidence.nli_checker import NLIScore
from app.retrieval.models import RetrievedChunk


class _NLIPredictor(Protocol):
    def predict_batch(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
        ...


@dataclass(frozen=True)
class ContradictionPair:
    """A pair of retrieved passages that conflict with each other."""

    chunk_a_id: str
    chunk_b_id: str
    contradiction_score: float
    entailment_score: float
    snippet_a: str
    snippet_b: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ConsistencyReport:
    """Summary of cross-passage agreement and conflict."""

    consistency_score: float
    max_contradiction: float
    mean_entailment: float
    has_contradiction: bool
    contradiction_pairs: list[ContradictionPair]

    def to_dict(self) -> dict[str, object]:
        return {
            "consistency_score": self.consistency_score,
            "max_contradiction": self.max_contradiction,
            "mean_entailment": self.mean_entailment,
            "has_contradiction": self.has_contradiction,
            "contradiction_pairs": [p.to_dict() for p in self.contradiction_pairs],
        }


class ConsistencyAnalyzer:
    """Detects contradictions across retrieved passages."""

    def __init__(
        self,
        nli_checker: _NLIPredictor,
        contradiction_threshold: float = 0.50,
    ) -> None:
        self.nli_checker = nli_checker
        self.contradiction_threshold = contradiction_threshold

    def analyze(self, chunks: list[RetrievedChunk]) -> ConsistencyReport:
        """Run pairwise NLI across retrieved chunks to measure consistency."""
        if len(chunks) <= 1:
            return ConsistencyReport(
                consistency_score=1.0,
                max_contradiction=0.0,
                mean_entailment=1.0 if chunks else 0.0,
                has_contradiction=False,
                contradiction_pairs=[],
            )

        pair_indices: list[tuple[int, int]] = []
        nli_inputs: list[tuple[str, str]] = []
        for i in range(len(chunks)):
            for j in range(i + 1, len(chunks)):
                pair_indices.append((i, j))
                nli_inputs.append((chunks[i].chunk.text, chunks[j].chunk.text))

        scores = self.nli_checker.predict_batch(nli_inputs)

        max_contra = 0.0
        entailments: list[float] = []
        conflicts: list[ContradictionPair] = []

        for (i, j), score in zip(pair_indices, scores):
            entailments.append(score.entailment)
            if score.contradiction > max_contra:
                max_contra = score.contradiction
            if score.contradiction >= self.contradiction_threshold:
                conflicts.append(
                    ContradictionPair(
                        chunk_a_id=chunks[i].chunk.chunk_id,
                        chunk_b_id=chunks[j].chunk.chunk_id,
                        contradiction_score=round(score.contradiction, 4),
                        entailment_score=round(score.entailment, 4),
                        snippet_a=chunks[i].chunk.text[:140].replace("\n", " "),
                        snippet_b=chunks[j].chunk.text[:140].replace("\n", " "),
                    )
                )

        mean_ent = sum(entailments) / len(entailments) if entailments else 0.0
        consistency = max(0.0, min(1.0, 1.0 - max_contra))

        return ConsistencyReport(
            consistency_score=round(consistency, 4),
            max_contradiction=round(max_contra, 4),
            mean_entailment=round(mean_ent, 4),
            has_contradiction=len(conflicts) > 0,
            contradiction_pairs=conflicts,
        )
