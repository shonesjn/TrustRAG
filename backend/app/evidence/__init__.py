"""Evidence evaluation package (NLI, consistency, and sufficiency) for TrustRAG."""

from app.evidence.consistency import ConsistencyAnalyzer, ConsistencyReport, ContradictionPair
from app.evidence.nli_checker import NLIChecker, NLILabel, NLIScore
from app.evidence.sufficiency import (
    EvidenceAssessment,
    EvidenceStatus,
    EvidenceSufficiencyEvaluator,
)

__all__ = [
    "ConsistencyAnalyzer",
    "ConsistencyReport",
    "ContradictionPair",
    "EvidenceAssessment",
    "EvidenceStatus",
    "EvidenceSufficiencyEvaluator",
    "NLIChecker",
    "NLILabel",
    "NLIScore",
]
