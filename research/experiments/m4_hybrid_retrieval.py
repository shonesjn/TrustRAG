"""Milestone 4: Hybrid Retrieval (BM25 + FAISS + RRF + Cross-Encoder) & Evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.embeddings.embedder import Embedder
from app.evaluation import QueryEvaluationCase, evaluate_retrieval
from app.ingestion import ingest_pdf
from app.ingestion.chunker import Chunk
from app.retrieval import (
    BM25SearchIndex,
    CrossEncoderReranker,
    HybridRetriever,
    VectorSearchIndex,
)

SAMPLE_PASSAGES = [
    (
        "agri_c01",
        "The proposed irrigation mechanism combines capacitive soil-moisture probes with "
        "solar-powered solenoid drip valves to deliver water directly to crop roots.",
    ),
    (
        "agri_c02",
        "Drip-line pressure regulators maintain uniform emitter flow across sloped terrain "
        "and reduce evaporation losses compared to overhead sprinklers.",
    ),
    (
        "agri_c03",
        "Weather-based evapotranspiration schedules adjust daily watering duration using "
        "ambient temperature, humidity, and wind speed forecasts.",
    ),
    (
        "agri_c04",
        "Traditional flood irrigation submerges entire fields, causing significant runoff "
        "and nutrient leaching in sandy soils.",
    ),
    (
        "agri_c05",
        "LoRaWAN wireless nodes transmit field telemetry every fifteen minutes to a central "
        "gateway with a battery autonomy of eighteen months.",
    ),
    (
        "agri_c06",
        "Satellite NDVI vegetation indices detect early drought stress across large-scale "
        "wheat and maize plantations.",
    ),
    (
        "agri_c07",
        "A microcontroller-based closed-loop controller triggers fertigation pulses only "
        "when root-zone electrical conductivity drops below threshold.",
    ),
    (
        "agri_c08",
        "Rainwater harvesting cisterns store monsoon runoff in lined underground tanks "
        "for dry-season supplemental watering.",
    ),
]

EVAL_CASES = [
    QueryEvaluationCase(
        query="What is the proposed irrigation mechanism?",
        relevant_ids={"agri_c01"},
    ),
    QueryEvaluationCase(
        query="How do wireless sensors send field measurements to the hub?",
        relevant_ids={"agri_c05"},
    ),
    QueryEvaluationCase(
        query="How is water saved on uneven or sloped farmland?",
        relevant_ids={"agri_c02"},
    ),
    QueryEvaluationCase(
        query="When does the system inject fertilizer into the water supply?",
        relevant_ids={"agri_c07"},
    ),
    QueryEvaluationCase(
        query="How are crops monitored from space for water shortage?",
        relevant_ids={"agri_c06"},
    ),
]


def _build_sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id=cid,
            text=text,
            document_name="smart_agriculture_study.pdf",
            page_number=idx,
            chunk_index=idx,
            page_chunk_index=1,
            char_count=len(text),
            strategy="recursive",
        )
        for idx, (cid, text) in enumerate(SAMPLE_PASSAGES, start=1)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="TrustRAG M4: Hybrid Retrieval & Reranking")
    parser.add_argument(
        "--pdf",
        type=str,
        default=None,
        help="Optional PDF path to search instead of the built-in benchmark corpus.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="What is the proposed irrigation mechanism?",
        help="Query to inspect across BM25, FAISS, RRF, and Cross-Encoder reranking.",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of results to display.")
    args = parser.parse_args()

    print("Loading Embedder and Cross-Encoder Reranker...")
    embedder = Embedder("all-MiniLM-L6-v2")
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    retriever = HybridRetriever(
        vector_index=VectorSearchIndex(embedder=embedder),
        bm25_index=BM25SearchIndex(),
        reranker=reranker,
    )

    if args.pdf:
        chunks = ingest_pdf(args.pdf, chunk_size=800, chunk_overlap=120)
        print(f"Indexed {len(chunks)} chunks from {args.pdf}\n")
    else:
        chunks = _build_sample_chunks()
        print(f"Indexed {len(chunks)} sample passages.\n")

    retriever.add_chunks(chunks)

    print(f'Query: "{args.query}"')
    print("=" * 78)

    stages = [
        ("Dense (FAISS)", retriever.search_dense(args.query, top_k=args.top_k)),
        ("Sparse (BM25)", retriever.search_sparse(args.query, top_k=args.top_k)),
        (
            "Hybrid (RRF)",
            retriever.search_hybrid(args.query, top_k=args.top_k, use_reranker=False),
        ),
        (
            "Hybrid + Cross-Encoder",
            retriever.search_hybrid(args.query, top_k=args.top_k, use_reranker=True),
        ),
    ]

    for title, hits in stages:
        print(f"\n[{title}]")
        for hit in hits:
            preview = hit.chunk.text.replace("\n", " ")
            if len(preview) > 88:
                preview = preview[:85] + "..."
            print(
                f"  #{hit.rank} | score={hit.score:.4f} | {hit.chunk.chunk_id} "
                f"(p.{hit.chunk.page_number}): {preview}"
            )

    if not args.pdf:
        k = args.top_k
        print("\n" + "=" * 78)
        print(f"Retrieval Evaluation Comparison (n={len(EVAL_CASES)} queries, K={k})")
        print("-" * 78)
        print(f"{'Method':<26} {'Recall@' + str(k):>12} {'MRR':>12} {'nDCG@' + str(k):>12}")
        print("-" * 78)

        methods = [
            ("Dense (FAISS)", lambda q, kk: retriever.search_dense(q, top_k=kk)),
            ("Sparse (BM25)", lambda q, kk: retriever.search_sparse(q, top_k=kk)),
            (
                "Hybrid (RRF)",
                lambda q, kk: retriever.search_hybrid(q, top_k=kk, use_reranker=False),
            ),
            (
                "Hybrid + Rerank",
                lambda q, kk: retriever.search_hybrid(q, top_k=kk, use_reranker=True),
            ),
        ]
        for name, fn in methods:
            metrics = evaluate_retrieval(EVAL_CASES, fn, k=k)
            print(
                f"{name:<26} "
                f"{metrics[f'recall@{k}']:>12.4f} "
                f"{metrics['mrr']:>12.4f} "
                f"{metrics[f'ndcg@{k}']:>12.4f}"
            )


if __name__ == "__main__":
    main()
