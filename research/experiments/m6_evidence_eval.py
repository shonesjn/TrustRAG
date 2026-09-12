"""Milestone 6: Evidence Sufficiency & Contradiction Detection Demo.

Tests a real Hugging Face NLI model (cross-encoder/nli-deberta-v3-small) on:
  1. Supporting evidence
  2. Contradictory passages (95.6% vs 92.4% accuracy)
  3. Insufficient (neutral) evidence
"""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.evidence import EvidenceSufficiencyEvaluator, NLIChecker
from app.ingestion.chunker import Chunk
from app.retrieval.models import RetrievedChunk


def _hit(cid: str, text: str, score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=cid,
            text=text,
            document_name="demo.pdf",
            page_number=1,
            chunk_index=1,
            page_chunk_index=1,
            char_count=len(text),
            strategy="recursive",
        ),
        score=score,
        retriever="hybrid_reranked",
        rank=1,
    )


def main() -> None:
    print("Loading NLI model 'cross-encoder/nli-deberta-v3-small'...")
    nli = NLIChecker()
    evaluator = EvidenceSufficiencyEvaluator(nli_checker=nli)

    cases = [
        (
            "Case 1: Supporting Evidence",
            "ASET is an adaptive Reinforcement Learning algorithm for edge inference scheduling.",
            [
                _hit(
                    "c_sup_1",
                    "The paper introduces ASET, an adaptive algorithm based on Reinforcement Learning, "
                    "for scheduling inference workloads at the network edge.",
                ),
                _hit(
                    "c_sup_2",
                    "ASET optimizes the binding between inference stream requests and available DNN models.",
                ),
            ],
        ),
        (
            "Case 2: Contradictory Passages",
            "The system achieved 95.6% accuracy.",
            [
                _hit("c_con_1", "The system achieved 95.6% accuracy."),
                _hit("c_con_2", "The system achieved 92.4% accuracy."),
            ],
        ),
        (
            "Case 3: Insufficient (Neutral) Evidence",
            "The proposed system reduces battery drain by 40% on mobile phones.",
            [
                _hit(
                    "c_ins_1",
                    "The dataset contains 10,000 labeled images collected under daylight conditions.",
                ),
                _hit(
                    "c_ins_2",
                    "All experiments were executed on a cluster of four NVIDIA A100 GPUs.",
                ),
            ],
        ),
    ]

    for title, claim, passages in cases:
        assessment = evaluator.evaluate(claim, passages)
        print("\n" + "=" * 72)
        print(title)
        print(f"Claim: {claim}")
        print(
            f"Status: {assessment.status.upper()} | "
            f"Support={assessment.support_score:.4f} | "
            f"Contradiction={assessment.contradiction_score:.4f} | "
            f"Neutral={assessment.neutral_score:.4f} | "
            f"Consistency={assessment.consistency.consistency_score:.4f}"
        )
        if assessment.consistency.contradiction_pairs:
            pair = assessment.consistency.contradiction_pairs[0]
            print(
                f"Conflict detected: {pair.chunk_a_id} vs {pair.chunk_b_id} "
                f"(contradiction={pair.contradiction_score:.4f})"
            )


if __name__ == "__main__":
    main()
