"""Audit Part H (7 Robustness Scenarios) and Part I (Computational Performance)."""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import psutil

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.confidence import DecisionEngine, FeatureExtractor, TrustRAGPipeline
from app.confidence.decision_engine import _default_heuristic_confidence
from app.config import settings
from app.embeddings.embedder import Embedder
from app.evidence import EvidenceSufficiencyEvaluator, NLIChecker
from app.generation import AnswerGenerator, create_llm_client
from app.ingestion import ingest_pdf
from app.ingestion.chunker import Chunk
from app.retrieval import (
    BM25SearchIndex,
    CrossEncoderReranker,
    HybridRetriever,
    VectorSearchIndex,
)

OUT_ROB = ROOT_DIR / "research_results" / "robustness"
OUT_EFF = ROOT_DIR / "research_results" / "efficiency"
OUT_SYS = ROOT_DIR / "research_results" / "system_verification"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _chunk(cid: str, text: str, page: int = 1) -> Chunk:
    return Chunk(cid, text, "stress_test.pdf", page, 1, 1, len(text), "recursive")


def run_robustness_and_efficiency() -> dict[str, object]:
    embedder = Embedder(settings.embedding_model)
    reranker = CrossEncoderReranker(settings.reranker_model)
    nli = NLIChecker()
    evaluator = EvidenceSufficiencyEvaluator(nli_checker=nli)
    llm_client = create_llm_client(settings)
    generator = AnswerGenerator(llm_client=llm_client)

    # --- PART H: 7 Robustness & Perturbation Scenarios ---
    paper_chunks = ingest_pdf(r"D:\Downloads\Paper 1.pdf", settings.chunk_size, settings.chunk_overlap)

    scenarios = [
        {
            "scenario": "1_missing_evidence",
            "query": "What is the battery life of an iPhone 15 in hours?",
            "chunks": paper_chunks,
            "expected_behavior": "abstain",
            "origin": "real_pdf_unanswerable",
        },
        {
            "scenario": "2_irrelevant_passages",
            "query": "How does photosynthesis convert sunlight into glucose?",
            "chunks": paper_chunks,
            "expected_behavior": "abstain",
            "origin": "real_pdf_irrelevant",
        },
        {
            "scenario": "3_contradictory_evidence",
            "query": "What accuracy did the system achieve?",
            "chunks": [
                _chunk("conf_1", "The proposed system achieved 95.6% accuracy on the benchmark test split.", 1),
                _chunk("conf_2", "The proposed system achieved 92.4% accuracy on the benchmark test split.", 2),
                _chunk("conf_3", "Experiments were conducted with standard hyperparameters.", 3),
            ],
            "expected_behavior": "conflict",
            "origin": "artificial_perturbation",
        },
        {
            "scenario": "4_misleading_evidence",
            "query": "What is the ASET scheduling algorithm's accuracy on ImageNet?",
            "chunks": [
                _chunk("mis_1", "ASET schedules DNN inference workloads at the network edge to satisfy delay requirements.", 1),
                _chunk("mis_2", "ResNet-50 achieved 76.1% top-1 accuracy on ImageNet in prior literature.", 2),
            ],
            "expected_behavior": "abstain",
            "origin": "artificial_perturbation",
        },
        {
            "scenario": "5_partial_evidence",
            "query": "What learning rate and batch size did ASET use during training?",
            "chunks": paper_chunks,
            "expected_behavior": "abstain_or_retrieve",
            "origin": "real_pdf_partial",
        },
        {
            "scenario": "6_noisy_fragmented_pdf",
            "query": "What is ASET?",
            "chunks": paper_chunks,  # Paper 1.pdf includes noisy 2-column chart/legend fragments (e.g. c0047)
            "expected_behavior": "answer",
            "origin": "real_pdf_noisy",
        },
        {
            "scenario": "7_multi_hop_question",
            "query": "How does ASET optimize DNN model binding and what metric does it maximize?",
            "chunks": paper_chunks,
            "expected_behavior": "answer",
            "origin": "real_pdf_multihop",
        },
    ]

    rob_rows = []
    for sc in scenarios:
        ret = HybridRetriever(VectorSearchIndex(embedder=embedder), BM25SearchIndex(), reranker=reranker)
        ret.add_chunks(sc["chunks"])
        pipe = TrustRAGPipeline(ret, generator, evaluator, FeatureExtractor(), decision_engine=DecisionEngine())
        t0 = time.perf_counter()
        res = pipe.run(sc["query"], top_k=3, candidate_k=10, use_reranker=True)
        elapsed = time.perf_counter() - t0
        rob_rows.append({
            "scenario": sc["scenario"],
            "origin": sc["origin"],
            "query": sc["query"],
            "expected_behavior": sc["expected_behavior"],
            "actual_decision": res.decision,
            "confidence": round(res.confidence, 4),
            "evidence_status": res.evidence.status,
            "support_score": res.evidence.support_score,
            "contradiction_score": res.evidence.contradiction_score,
            "consistency_score": res.evidence.consistency.consistency_score,
            "retrieval_attempts": res.retrieval_attempts,
            "latency_sec": round(elapsed, 3),
            "answer_preview": res.answer[:160].replace("\n", " "),
        })

    _write_csv(OUT_ROB / "robustness_7_scenarios.csv", rob_rows)

    # --- PART I: Computational Performance (Conventional RAG vs. TrustRAG) ---
    proc = psutil.Process(os.getpid())
    ret_paper = HybridRetriever(VectorSearchIndex(embedder=embedder), BM25SearchIndex(), reranker=reranker)
    ret_paper.add_chunks(paper_chunks)
    fe = FeatureExtractor()
    engine = DecisionEngine()

    bench_queries = [
        "What is ASET?",
        "What problem does ASET solve at the network edge?",
        "What is the battery life of an iPhone 15 in hours?",
    ]

    conv_latencies = []
    trust_rows = []
    for q in bench_queries:
        # Conventional RAG timing
        t0 = time.perf_counter()
        hits = ret_paper.search_hybrid(q, top_k=3, candidate_k=10, use_reranker=True)
        t_ret = time.perf_counter() - t0

        t1 = time.perf_counter()
        ans = generator.generate(q, hits)
        t_llm = time.perf_counter() - t1
        conv_total = t_ret + t_llm
        conv_latencies.append({"query": q, "retrieval_s": t_ret, "llm_s": t_llm, "total_s": conv_total})

        # TrustRAG added stages (NLI + consistency + features + decision)
        t2 = time.perf_counter()
        ev = evaluator.evaluate(ans.answer, hits)
        t_nli = time.perf_counter() - t2

        t3 = time.perf_counter()
        feats = fe.extract(hits, ev, answer_text=ans.answer)
        conf = _default_heuristic_confidence(feats)
        dec, _ = engine.decide(conf, ev, attempt=1)
        t_conf = time.perf_counter() - t3

        trust_rows.append({
            "query": q,
            "retrieval_s": round(t_ret, 4),
            "llm_s": round(t_llm, 4),
            "nli_s": round(t_nli, 4),
            "confidence_decision_s": round(t_conf, 6),
            "conventional_total_s": round(conv_total, 4),
            "trustrag_total_s": round(conv_total + t_nli + t_conf, 4),
            "decision": dec,
            "rss_memory_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
        })

    _write_csv(OUT_EFF / "latency_benchmark.csv", trust_rows)
    eff_summary = {
        "hardware": {
            "cpu_cores_logical": os.cpu_count(),
            "total_ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
            "cuda_available": False,
        },
        "avg_retrieval_s": round(sum(r["retrieval_s"] for r in trust_rows) / len(trust_rows), 4),
        "avg_llm_s": round(sum(r["llm_s"] for r in trust_rows) / len(trust_rows), 4),
        "avg_nli_s": round(sum(r["nli_s"] for r in trust_rows) / len(trust_rows), 4),
        "avg_confidence_decision_s": round(sum(r["confidence_decision_s"] for r in trust_rows) / len(trust_rows), 6),
        "avg_conventional_total_s": round(sum(r["conventional_total_s"] for r in trust_rows) / len(trust_rows), 4),
        "avg_trustrag_total_s": round(sum(r["trustrag_total_s"] for r in trust_rows) / len(trust_rows), 4),
        "process_rss_mb": trust_rows[-1]["rss_memory_mb"],
    }
    (OUT_EFF / "efficiency_summary.json").write_text(json.dumps(eff_summary, indent=2), encoding="utf-8")

    # Save system verification config snapshot
    sys_cfg = {
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "nli_model": "cross-encoder/nli-deberta-v3-small",
        "llm_provider": settings.llm_provider,
        "ollama_model": settings.ollama_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "default_top_k": settings.default_top_k,
        "default_candidate_k": settings.default_candidate_k,
        "decision_thresholds": {"answer": 0.65, "retrieve": 0.35, "max_attempts": 2},
        "nli_thresholds": {"entailment": 0.55, "contradiction": 0.65},
    }
    (OUT_SYS / "system_config.json").write_text(json.dumps(sys_cfg, indent=2), encoding="utf-8")

    return {"robustness": rob_rows, "efficiency": eff_summary}


if __name__ == "__main__":
    print(json.dumps(run_robustness_and_efficiency(), indent=2))
