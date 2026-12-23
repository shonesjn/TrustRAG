"""Audit Part B (Retrieval) and Part C (NLI & Cross-Passage Consistency)."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.embeddings.embedder import Embedder
from app.evaluation.metrics import evaluate_retrieval, mrr, ndcg_at_k, recall_at_k
from app.evidence import ConsistencyAnalyzer, EvidenceSufficiencyEvaluator, NLIChecker
from app.ingestion.chunker import Chunk
from app.retrieval import (
    BM25SearchIndex,
    CrossEncoderReranker,
    HybridRetriever,
    VectorSearchIndex,
)

OUT_RET = ROOT_DIR / "research_results" / "retrieval"
OUT_NLI = ROOT_DIR / "research_results" / "nli_evidence"
OUT_FIG = ROOT_DIR / "research_results" / "figures"

# Original 8 passages + 5 queries from m4_hybrid_retrieval.py, expanded to 20 passages & 20 queries.
CORPUS_DOCS = [
    ("c01", "The proposed irrigation mechanism combines capacitive soil-moisture probes with solar-powered solenoid drip valves to deliver water directly to crop roots."),
    ("c02", "Drip-line pressure regulators maintain uniform emitter flow across sloped terrain and reduce evaporation losses compared to overhead sprinklers."),
    ("c03", "Weather-based evapotranspiration schedules adjust daily watering duration using ambient temperature, humidity, and wind speed forecasts."),
    ("c04", "Traditional flood irrigation submerges entire fields, causing significant runoff and nutrient leaching in sandy soils."),
    ("c05", "LoRaWAN wireless nodes transmit field telemetry every fifteen minutes to a central gateway with a battery autonomy of eighteen months."),
    ("c06", "Satellite NDVI vegetation indices detect early drought stress across large-scale wheat and maize plantations."),
    ("c07", "A microcontroller-based closed-loop controller triggers fertigation pulses only when root-zone electrical conductivity drops below threshold."),
    ("c08", "Rainwater harvesting cisterns store monsoon runoff in lined underground tanks for dry-season supplemental watering."),
    ("c09", "ASET is an adaptive Reinforcement Learning scheduler that assigns DNN inference workloads across heterogeneous edge-cloud clusters."),
    ("c10", "Static scheduling policies such as round-robin and least-impedance fail to adapt under bursty edge inference arrival rates."),
    ("c11", "Double Deep Q-Networks reduce action-value overestimation bias during reinforcement learning policy updates."),
    ("c12", "Reciprocal Rank Fusion merges sparse BM25 and dense FAISS rankings using 1 / (60 + rank) without requiring score normalization."),
    ("c13", "Cross-encoder rerankers jointly encode query and passage tokens via full self-attention to refine top-k retrieval precision."),
    ("c14", "PyMuPDF extracts page-level text from PDF documents while preserving page numbers for downstream citation traceability."),
    ("c15", "DeBERTa-v3 NLI models classify premise-hypothesis pairs into entailment, contradiction, and neutral probabilities."),
    ("c16", "Expected Calibration Error measures the weighted gap between predicted confidence bins and empirical accuracy."),
    ("c17", "Selective prediction trades coverage for lower risk by abstaining on low-confidence queries."),
    ("c18", "Brier score evaluates probabilistic calibration as the mean squared error between predicted probabilities and binary outcomes."),
    ("c19", "Platt scaling fits a logistic regression sigmoid on held-out validation logits to calibrate classifier probabilities."),
    ("c20", "Blockchain-based criminal case diaries store cryptographic hashes of investigation records to prevent tampering."),
]

M4_5_QUERIES = [
    ("What is the proposed irrigation mechanism?", {"c01"}),
    ("How do wireless sensors send field measurements to the hub?", {"c05"}),
    ("How is water saved on uneven or sloped farmland?", {"c02"}),
    ("When does the system inject fertilizer into the water supply?", {"c07"}),
    ("How are crops monitored from space for water shortage?", {"c06"}),
]

EXPANDED_20_QUERIES = M4_5_QUERIES + [
    ("How do evapotranspiration schedules decide daily watering length?", {"c03"}),
    ("Why does flood irrigation waste water and nutrients?", {"c04"}),
    ("Where is monsoon rainwater stored for dry seasons?", {"c08"}),
    ("What is ASET and what learning method does it use?", {"c09"}),
    ("Why do static edge scheduling policies struggle with bursty traffic?", {"c10"}),
    ("How does Double DQN improve Q-value estimation?", {"c11"}),
    ("How does Reciprocal Rank Fusion combine BM25 and dense rankings?", {"c12"}),
    ("Why are cross-encoders more accurate than bi-encoders for reranking?", {"c13"}),
    ("Which library extracts PDF text with page numbers?", {"c14"}),
    ("What three classes does DeBERTa NLI predict?", {"c15"}),
    ("What does Expected Calibration Error measure?", {"c16"}),
    ("How does selective prediction reduce error risk?", {"c17"}),
    ("What is the mathematical definition of Brier score?", {"c18"}),
    ("How does Platt scaling calibrate model probabilities?", {"c19"}),
    ("How do blockchain case diaries prevent record tampering?", {"c20"}),
]


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for cid in retrieved_ids[:k] if cid in relevant_ids)
    return hits / k


def run_retrieval_audit() -> dict[str, object]:
    chunks = [
        Chunk(
            chunk_id=cid,
            text=text,
            document_name="audit_corpus.pdf",
            page_number=i,
            chunk_index=i,
            page_chunk_index=1,
            char_count=len(text),
            strategy="recursive",
        )
        for i, (cid, text) in enumerate(CORPUS_DOCS, start=1)
    ]

    embedder = Embedder("all-MiniLM-L6-v2")
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    retriever = HybridRetriever(
        vector_index=VectorSearchIndex(embedder=embedder),
        bm25_index=BM25SearchIndex(),
        reranker=reranker,
    )
    retriever.add_chunks(chunks)

    methods = {
        "BM25": lambda q, k: retriever.search_sparse(q, top_k=k),
        "FAISS_Dense": lambda q, k: retriever.search_dense(q, top_k=k),
        "Hybrid_RRF": lambda q, k: retriever.search_hybrid(q, top_k=k, candidate_k=20, use_reranker=False),
        "Hybrid_Rerank": lambda q, k: retriever.search_hybrid(q, top_k=k, candidate_k=20, use_reranker=True),
    }

    # 1. Verify original 5-query M4 set (on first 8 docs so it matches M4 corpus size)
    m4_retriever = HybridRetriever(
        vector_index=VectorSearchIndex(embedder=embedder),
        bm25_index=BM25SearchIndex(),
        reranker=reranker,
    )
    m4_retriever.add_chunks(chunks[:8])
    m4_methods = {
        "BM25": lambda q, k: m4_retriever.search_sparse(q, top_k=k),
        "FAISS_Dense": lambda q, k: m4_retriever.search_dense(q, top_k=k),
        "Hybrid_RRF": lambda q, k: m4_retriever.search_hybrid(q, top_k=k, candidate_k=8, use_reranker=False),
        "Hybrid_Rerank": lambda q, k: m4_retriever.search_hybrid(q, top_k=k, candidate_k=8, use_reranker=True),
    }
    from app.evaluation.metrics import QueryEvaluationCase
    m4_cases = [QueryEvaluationCase(q, rel) for q, rel in M4_5_QUERIES]
    m4_summary = {name: evaluate_retrieval(m4_cases, fn, k=3) for name, fn in m4_methods.items()}

    # 2. Expanded 20-query evaluation across K in {1, 3, 5, 10}
    summary_rows: list[dict[str, object]] = []
    raw_rows: list[dict[str, object]] = []
    ks = (1, 3, 5, 10)

    for method_name, fn in methods.items():
        agg: dict[str, list[float]] = {"mrr": []}
        for k in ks:
            agg[f"recall@{k}"] = []
            agg[f"precision@{k}"] = []
            agg[f"ndcg@{k}"] = []

        for q_idx, (query, rel_ids) in enumerate(EXPANDED_20_QUERIES, start=1):
            hits = fn(query, 10)
            ret_ids = [h.chunk.chunk_id for h in hits]
            q_mrr = mrr(ret_ids, rel_ids)
            agg["mrr"].append(q_mrr)

            row_raw: dict[str, object] = {
                "method": method_name,
                "query_id": q_idx,
                "query": query,
                "relevant_ids": ";".join(sorted(rel_ids)),
                "top10_ids": ";".join(ret_ids),
                "mrr": round(q_mrr, 4),
            }
            for k in ks:
                rk = recall_at_k(ret_ids, rel_ids, k)
                pk = precision_at_k(ret_ids, rel_ids, k)
                nk = ndcg_at_k(ret_ids, rel_ids, k)
                agg[f"recall@{k}"].append(rk)
                agg[f"precision@{k}"].append(pk)
                agg[f"ndcg@{k}"].append(nk)
                row_raw[f"recall@{k}"] = round(rk, 4)
                row_raw[f"precision@{k}"] = round(pk, 4)
                row_raw[f"ndcg@{k}"] = round(nk, 4)
            raw_rows.append(row_raw)

        summary_row: dict[str, object] = {"method": method_name, "n_queries": len(EXPANDED_20_QUERIES), "mrr": round(float(np.mean(agg["mrr"])), 4)}
        for k in ks:
            summary_row[f"recall@{k}"] = round(float(np.mean(agg[f"recall@{k}"])), 4)
            summary_row[f"precision@{k}"] = round(float(np.mean(agg[f"precision@{k}"])), 4)
            summary_row[f"ndcg@{k}"] = round(float(np.mean(agg[f"ndcg@{k}"])), 4)
        summary_rows.append(summary_row)

    _write_csv(OUT_RET / "expanded_20q_summary.csv", summary_rows)
    _write_csv(OUT_RET / "expanded_20q_predictions.csv", raw_rows)
    (OUT_RET / "m4_5q_verification.json").write_text(json.dumps(m4_summary, indent=2), encoding="utf-8")

    # Plot Recall@K & MRR/nDCG@3
    plt.figure(figsize=(8, 4.8))
    x = np.arange(len(summary_rows))
    w = 0.25
    plt.bar(x - w, [r["recall@1"] for r in summary_rows], width=w, label="Recall@1")
    plt.bar(x, [r["recall@3"] for r in summary_rows], width=w, label="Recall@3")
    plt.bar(x + w, [r["mrr"] for r in summary_rows], width=w, label="MRR")
    plt.xticks(x, [r["method"] for r in summary_rows])
    plt.ylim(0, 1.08)
    plt.ylabel("Score")
    plt.title("Retrieval Evaluation (Expanded 20-Query Internal Benchmark)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_FIG / "retrieval_comparison.png", dpi=200)
    plt.close()

    return {"m4_5q": m4_summary, "expanded_20q": summary_rows}


def run_nli_audit() -> dict[str, object]:
    nli = NLIChecker("cross-encoder/nli-deberta-v3-small")

    # 30 author-constructed, manually reviewed NLI examples across 4 evidence categories:
    # Supporting (10 -> entailment), Contradictory (8 -> contradiction),
    # Irrelevant (6 -> neutral), Partially supporting (6 -> neutral)
    nli_cases = [
        # Supporting (entailment)
        ("The system achieved 95.6% accuracy on the held-out test set.", "The model reached 95.6% accuracy on the test set.", "entailment", "supporting"),
        ("ASET uses reinforcement learning to schedule DNN inference at the edge.", "ASET is an RL-based edge inference scheduler.", "entailment", "supporting"),
        ("LoRaWAN nodes transmit telemetry every 15 minutes with an 18-month battery.", "LoRaWAN sensors send data every fifteen minutes.", "entailment", "supporting"),
        ("PyMuPDF extracts text page by page while keeping page numbers.", "PyMuPDF preserves page numbers during text extraction.", "entailment", "supporting"),
        ("Reciprocal Rank Fusion combines rankings using 1 / (60 + rank).", "RRF merges ranked lists without score normalization.", "entailment", "supporting"),
        ("Drip irrigation reduces evaporation losses on sloped terrain.", "Drip irrigation lowers water loss from evaporation.", "entailment", "supporting"),
        ("Rainwater cisterns store monsoon runoff underground for dry seasons.", "Monsoon water is stored underground for dry-season irrigation.", "entailment", "supporting"),
        ("Expected Calibration Error measures the gap between confidence and accuracy.", "ECE quantifies confidence-accuracy miscalibration.", "entailment", "supporting"),
        ("Platt scaling fits a logistic sigmoid on validation outputs.", "Platt scaling calibrates probabilities with a sigmoid.", "entailment", "supporting"),
        ("Double DQN reduces action-value overestimation bias.", "Double DQN mitigates Q-value overestimation.", "entailment", "supporting"),
        # Contradictory (contradiction)
        ("The system achieved 95.6% accuracy.", "The system achieved 92.4% accuracy.", "contradiction", "contradictory"),
        ("The battery autonomy is eighteen months.", "The battery lasts only two weeks.", "contradiction", "contradictory"),
        ("All experiments were executed on four NVIDIA A100 GPUs.", "All experiments were executed strictly on CPU without any GPU.", "contradiction", "contradictory"),
        ("ASET outperforms static policies under bursty traffic.", "ASET performs worse than every static policy under bursty traffic.", "contradiction", "contradictory"),
        ("The dataset contains 10,000 labeled images.", "The dataset contains only 250 labeled images.", "contradiction", "contradictory"),
        ("Flood irrigation causes high runoff and nutrient leaching.", "Flood irrigation completely eliminates runoff and leaching.", "contradiction", "contradictory"),
        ("The model abstains when confidence is below 0.65.", "The model always generates an answer regardless of confidence.", "contradiction", "contradictory"),
        ("Blockchain case diaries prevent record tampering.", "Blockchain case diaries allow silent record deletion.", "contradiction", "contradictory"),
        # Irrelevant (neutral)
        ("All experiments were executed on four NVIDIA A100 GPUs.", "The proposed irrigation valve reduces battery drain by 40%.", "neutral", "irrelevant"),
        ("Satellite NDVI indices monitor wheat and maize plantations.", "FastAPI serves REST endpoints using Pydantic schemas.", "neutral", "irrelevant"),
        ("PyMuPDF extracts text from PDF files.", "Docker containers isolate backend microservices.", "neutral", "irrelevant"),
        ("Tokenization splits sentences into subword units.", "Solar panels are mounted at a 30-degree tilt angle.", "neutral", "irrelevant"),
        ("Monsoon cisterns store rainwater underground.", "XGBoost uses gradient-boosted decision trees.", "neutral", "irrelevant"),
        ("Cosine similarity measures the angle between two vectors.", "The author acknowledges funding from Horizon Europe.", "neutral", "irrelevant"),
        # Partially supporting (neutral - premise mentions topic/part, does not entail full claim)
        ("ASET schedules inference workloads across edge clusters.", "ASET reduces cloud bandwidth costs by exactly 75%.", "neutral", "partial"),
        ("The paper evaluates accuracy and delay on an ISP topology.", "The paper evaluates energy consumption on mobile phones.", "neutral", "partial"),
        ("Capacitive soil-moisture probes measure root-zone water levels.", "Capacitive soil-moisture probes also measure soil nitrogen pH.", "neutral", "partial"),
        ("Cross-encoders jointly attend to query and passage tokens.", "Cross-encoders run 100 times faster than BM25.", "neutral", "partial"),
        ("Logistic regression and random forests were tested on confidence features.", "Neural networks outperformed XGBoost by 12% in ECE.", "neutral", "partial"),
        ("Selective prediction abstains on uncertain questions.", "Selective prediction guarantees 100% factual accuracy on answered queries.", "neutral", "partial"),
    ]

    preds = nli.predict_batch([(p, h) for p, h, _, _ in nli_cases])
    y_true = [gold for _, _, gold, _ in nli_cases]
    y_pred = [s.label for s in preds]

    labels = ["entailment", "contradiction", "neutral"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    acc = float(accuracy_score(y_true, y_pred))

    # Contradiction binary metrics (contradiction vs non-contradiction)
    y_true_con = [1 if y == "contradiction" else 0 for y in y_true]
    y_pred_con = [1 if y == "contradiction" else 0 for y in y_pred]
    tp = sum(1 for t, p in zip(y_true_con, y_pred_con) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true_con, y_pred_con) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true_con, y_pred_con) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true_con, y_pred_con) if t == 0 and p == 0)
    con_prec = tp / (tp + fp) if (tp + fp) else 0.0
    con_rec = tp / (tp + fn) if (tp + fn) else 0.0
    con_f1 = (2 * con_prec * con_rec / (con_prec + con_rec)) if (con_prec + con_rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0

    raw_nli_rows = []
    for i, ((p, h, gold, cat), s) in enumerate(zip(nli_cases, preds), start=1):
        raw_nli_rows.append({
            "id": i,
            "category": cat,
            "premise": p,
            "hypothesis": h,
            "gold_label": gold,
            "pred_label": s.label,
            "entailment_prob": round(s.entailment, 4),
            "contradiction_prob": round(s.contradiction, 4),
            "neutral_prob": round(s.neutral, 4),
            "correct": int(gold == s.label),
        })
    _write_csv(OUT_NLI / "nli_30_predictions.csv", raw_nli_rows)

    # Evaluate ConsistencyAnalyzer separately on 12 passage pairs (6 consistent, 6 contradictory)
    ca = ConsistencyAnalyzer(nli, contradiction_threshold=0.65)
    pair_cases = [
        ("The system achieved 95.6% accuracy.", "The system achieved 92.4% accuracy.", True),
        ("The sensor battery lasts 18 months.", "The sensor battery lasts only 14 days.", True),
        ("Experiments ran on four A100 GPUs.", "Experiments ran strictly on CPU with no GPU.", True),
        ("Dataset has 10,000 labeled images.", "Dataset has 250 labeled images.", True),
        ("ASET beats static policies under burst load.", "ASET underperforms all static policies under burst load.", True),
        ("Flood irrigation causes severe runoff.", "Flood irrigation prevents all runoff.", True),
        ("ASET schedules inference at the network edge.", "ASET optimizes DNN model binding for throughput.", False),
        ("Drip valves deliver water to crop roots.", "Soil-moisture probes monitor root-zone water.", False),
        ("LoRaWAN nodes send telemetry every 15 minutes.", "Gateway receives field measurements wirelessly.", False),
        ("PyMuPDF extracts text page by page.", "Chunks retain document name and page number.", False),
        ("Platt scaling fits a logistic sigmoid.", "ECE measures calibration gap across bins.", False),
        ("FAISS indexes normalized dense vectors.", "BM25 scores exact keyword term frequency.", False),
    ]
    pair_rows = []
    for idx, (t1, t2, is_conflict) in enumerate(pair_cases, start=1):
        c1 = Chunk("a", t1, "d.pdf", 1, 1, 1, len(t1), "recursive")
        c2 = Chunk("b", t2, "d.pdf", 2, 2, 1, len(t2), "recursive")
        from app.retrieval.models import RetrievedChunk
        rep = ca.analyze([RetrievedChunk(c1, 1.0, "test", 1), RetrievedChunk(c2, 0.9, "test", 2)])
        pair_rows.append({
            "pair_id": idx,
            "gold_conflict": is_conflict,
            "pred_conflict": rep.has_contradiction,
            "consistency_score": rep.consistency_score,
            "max_contradiction": rep.max_contradiction,
            "correct": int(is_conflict == rep.has_contradiction),
        })
    _write_csv(OUT_NLI / "consistency_12pairs.csv", pair_rows)

    # Plot NLI Confusion Matrix
    plt.figure(figsize=(5.5, 4.5))
    plt.imshow(cm, cmap="Reds")
    plt.xticks(range(3), labels)
    plt.yticks(range(3), labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"NLI Confusion Matrix (n=30, Acc={acc:.3f})")
    for i in range(3):
        for j in range(3):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_FIG / "nli_confusion_matrix.png", dpi=200)
    plt.close()

    summary = {
        "n_examples": len(nli_cases),
        "accuracy": round(acc, 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "per_class": {lbl: {k: round(float(v), 4) for k, v in report[lbl].items()} for lbl in labels},
        "confusion_matrix": cm.tolist(),
        "contradiction_binary": {
            "precision": round(con_prec, 4),
            "recall": round(con_rec, 4),
            "f1": round(con_f1, 4),
            "fpr": round(fpr, 4),
            "fnr": round(fnr, 4),
        },
        "consistency_pair_accuracy": round(sum(r["correct"] for r in pair_rows) / len(pair_rows), 4),
    }
    (OUT_NLI / "nli_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    ret = run_retrieval_audit()
    nli = run_nli_audit()
    print("RETRIEVAL_AUDIT:", json.dumps(ret, indent=2))
    print("NLI_AUDIT:", json.dumps(nli, indent=2))
