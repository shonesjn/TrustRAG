"""Extract and verify final paper-ready CSVs, analysis, and plots from existing results."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.confidence import FEATURE_NAMES, ConfidenceEstimator, DecisionEngine
from app.confidence.calibration import expected_calibration_error
from app.evidence import ConsistencyReport, EvidenceAssessment, NLIScore

RW_DIR = ROOT_DIR / "research_results" / "real_world_validation"
EFF_DIR = ROOT_DIR / "research_results" / "efficiency"
OUT_DIR = ROOT_DIR / "research_results" / "final_paper_results"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def part1_answerability_classification() -> dict[str, object]:
    """Evaluate existing seed=42 real-world model (no retraining) on held-out n_test=24."""
    feat_rows = _read_csv(RW_DIR / "extracted_features_12d.csv")
    raw_rows = _read_csv(RW_DIR / "raw_predictions.csv")

    X_all = np.array([[float(r[fn]) for fn in FEATURE_NAMES] for r in feat_rows], dtype=np.float32)
    y_all = np.array([int(r["is_answerable"]) for r in feat_rows], dtype=np.int32)

    # Exact seed=42 split from real_world_validation.py (n_train=40, n_val=16, n_test=24)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y_all))
    val_i, te_i = perm[40:56], perm[56:]
    X_val, y_val = X_all[val_i], y_all[val_i]
    X_te, y_te = X_all[te_i], y_all[te_i]

    # Load saved RF model (trained only on perm[:40]) and calibrate on val_i (perm[40:56])
    rf_est = ConfidenceEstimator.load(RW_DIR / "models" / "trustrag_real_rf.pkl")
    cal_rf = CalibratedClassifierCV(FrozenEstimator(rf_est.model), method="sigmoid")
    cal_rf.fit(X_val, y_val)
    probs = cal_rf.predict_proba(X_te)[:, 1]

    # Map to 4-way DecisionEngine outcomes
    engine = DecisionEngine(answer_threshold=0.65, retrieve_threshold=0.35, max_retrieval_attempts=2)
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    decisions: list[str] = []
    for i, row_idx in enumerate(te_i):
        ent = float(X_te[i, idx["max_entailment"]])
        contra = float(X_te[i, idx["max_contradiction"]])
        cons = float(X_te[i, idx["consistency_score"]])
        ev_status = raw_rows[row_idx]["evidence_status"]
        has_conflict = ev_status == "contradictory" or cons <= 0.35
        ev = EvidenceAssessment(
            status=ev_status,  # type: ignore[arg-type]
            support_score=ent,
            mean_entailment=float(X_te[i, idx["mean_entailment"]]),
            contradiction_score=contra,
            neutral_score=float(X_te[i, idx["mean_neutral"]]),
            coverage_ratio=float(X_te[i, idx["support_coverage_ratio"]]),
            consistency=ConsistencyReport(cons, contra, ent, has_conflict, []),
            passage_scores=[NLIScore(ent, contra, max(0.0, 1.0 - ent - contra), "entailment")],
        )
        is_ref = bool(int(raw_rows[row_idx]["is_refusal"]))
        dec, _ = engine.decide(float(probs[i]), ev, attempt=1, is_refusal=is_ref)
        decisions.append(dec)

    # 1) Probabilistic threshold (>= 0.5) binary answerability confusion matrix
    y_pred_bin = (probs >= 0.5).astype(np.int32)
    tp = int(np.sum((y_te == 1) & (y_pred_bin == 1)))
    tn = int(np.sum((y_te == 0) & (y_pred_bin == 0)))
    fp = int(np.sum((y_te == 0) & (y_pred_bin == 1)))
    fn = int(np.sum((y_te == 1) & (y_pred_bin == 0)))

    acc = (tp + tn) / len(y_te)
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    bal_acc = float(balanced_accuracy_score(y_te, y_pred_bin))
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_te, y_pred_bin, labels=[1, 0], zero_division=0
    )

    # 2) Decision-engine mapping (report RETRIEVE_AGAIN separately as ambiguous)
    dec_counts = {d: decisions.count(d) for d in ("answer", "abstain", "conflict", "retrieve_again")}
    ambiguous_indices = [i for i, d in enumerate(decisions) if d == "retrieve_again"]
    mapped_indices = [i for i, d in enumerate(decisions) if d != "retrieve_again"]
    y_te_map = np.array([y_te[i] for i in mapped_indices])
    y_pred_map = np.array([1 if decisions[i] == "answer" else 0 for i in mapped_indices])
    dec_tp = int(np.sum((y_te_map == 1) & (y_pred_map == 1)))
    dec_tn = int(np.sum((y_te_map == 0) & (y_pred_map == 0)))
    dec_fp = int(np.sum((y_te_map == 0) & (y_pred_map == 1)))
    dec_fn = int(np.sum((y_te_map == 1) & (y_pred_map == 0)))

    cm_rows = [
        {"evaluation_mode": "prob_threshold_0.50", "n_evaluated": len(y_te), "n_ambiguous_retrieve_again": 0, "TP": tp, "TN": tn, "FP": fp, "FN": fn},
        {"evaluation_mode": "decision_engine_unambiguous", "n_evaluated": len(mapped_indices), "n_ambiguous_retrieve_again": len(ambiguous_indices), "TP": dec_tp, "TN": dec_tn, "FP": dec_fp, "FN": dec_fn},
    ]
    _write_csv(OUT_DIR / "answerability_confusion_matrix.csv", cm_rows)

    metrics_rows = [
        {"scope": "overall_prob_0.50", "accuracy": round(acc, 4), "precision": round(float(p_cls[0]), 4), "recall": round(float(r_cls[0]), 4), "f1": round(float(f1_cls[0]), 4), "specificity": round(spec, 4), "balanced_accuracy": round(bal_acc, 4), "support": len(y_te)},
        {"scope": "answerable_class_1", "accuracy": round(acc, 4), "precision": round(float(p_cls[0]), 4), "recall": round(float(r_cls[0]), 4), "f1": round(float(f1_cls[0]), 4), "specificity": round(spec, 4), "balanced_accuracy": round(bal_acc, 4), "support": int(sup_cls[0])},
        {"scope": "unanswerable_class_0", "accuracy": round(acc, 4), "precision": round(float(p_cls[1]), 4), "recall": round(float(r_cls[1]), 4), "f1": round(float(f1_cls[1]), 4), "specificity": round(tp / (tp + fn) if (tp + fn) else 0.0, 4), "balanced_accuracy": round(bal_acc, 4), "support": int(sup_cls[1])},
    ]
    _write_csv(OUT_DIR / "answerability_metrics.csv", metrics_rows)

    cm_mat = np.array([[tp, fn], [fp, tn]])
    plt.figure(figsize=(5.2, 4.4))
    plt.imshow(cm_mat, cmap="Blues")
    plt.xticks([0, 1], ["Pred Answerable (1)", "Pred Unanswerable (0)"])
    plt.yticks([0, 1], ["True Answerable (1)", "True Unanswerable (0)"])
    plt.title(f"Answerability Confusion Matrix (Seed 42, n={len(y_te)})")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm_mat[i, j]), ha="center", va="center", fontweight="bold", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "answerability_confusion_matrix.png", dpi=200)
    plt.close()

    return {"cm": cm_rows, "metrics": metrics_rows, "decision_counts": dec_counts, "seed42_probs": probs, "seed42_y": y_te}


def part2_calibration(seed42_y: np.ndarray, seed42_probs: np.ndarray) -> list[dict[str, object]]:
    """Aggregate 3-seed calibration comparison and generate reliability & comparison plots."""
    rows = _read_csv(RW_DIR / "models_calibration_3seeds.csv")
    agg_rows: list[dict[str, object]] = []
    for m in ("logistic_regression", "random_forest", "xgboost"):
        for cal in ("uncalibrated", "sigmoid", "isotonic"):
            sub = [r for r in rows if r["model"] == m and r["calibration"] == cal]
            agg_rows.append({
                "model": m,
                "calibration": cal,
                "n_seeds": len(sub),
                "accuracy_mean": round(float(np.mean([float(r["accuracy"]) for r in sub])), 4),
                "accuracy_std": round(float(np.std([float(r["accuracy"]) for r in sub], ddof=1)), 4),
                "ece_mean": round(float(np.mean([float(r["ece"]) for r in sub])), 4),
                "ece_std": round(float(np.std([float(r["ece"]) for r in sub], ddof=1)), 4),
                "brier_mean": round(float(np.mean([float(r["brier"]) for r in sub])), 4),
                "brier_std": round(float(np.std([float(r["brier"]) for r in sub], ddof=1)), 4),
                "auroc_mean": round(float(np.mean([float(r["auroc"]) for r in sub])), 4),
                "auroc_std": round(float(np.std([float(r["auroc"]) for r in sub], ddof=1)), 4),
            })
    _write_csv(OUT_DIR / "calibration_metrics.csv", agg_rows)

    # Reliability diagram (reuse saved RF+Sigmoid & LogReg+Sigmoid on seed 42, n_bins=8)
    feat_rows = _read_csv(RW_DIR / "extracted_features_12d.csv")
    X_all = np.array([[float(r[fn]) for fn in FEATURE_NAMES] for r in feat_rows], dtype=np.float32)
    y_all = np.array([int(r["is_answerable"]) for r in feat_rows], dtype=np.int32)
    perm = np.random.default_rng(42).permutation(len(y_all))
    X_val, y_val = X_all[perm[40:56]], y_all[perm[40:56]]
    X_te = X_all[perm[56:]]

    lr_est = ConfidenceEstimator.load(RW_DIR / "models" / "trustrag_real_logreg.pkl")
    cal_lr = CalibratedClassifierCV(FrozenEstimator(lr_est.model), method="sigmoid").fit(X_val, y_val)
    lr_probs = cal_lr.predict_proba(X_te)[:, 1]

    plt.figure(figsize=(6.4, 5.0))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for lbl, pr in [("Random Forest + Sigmoid", seed42_probs), ("Logistic Regression + Sigmoid", lr_probs)]:
        bins = np.linspace(0.0, 1.0, 9)
        xs, ys = [], []
        for i in range(8):
            mask = (pr >= bins[i]) & (pr <= bins[i + 1] if i == 7 else pr < bins[i + 1])
            if np.sum(mask) > 0:
                xs.append(float(np.mean(pr[mask])))
                ys.append(float(np.mean(seed42_y[mask])))
        ece_val = expected_calibration_error(seed42_y, pr, n_bins=8)
        plt.plot(xs, ys, marker="o", label=f"{lbl} (ECE={ece_val:.3f})")
    plt.xlabel("Mean Predicted Confidence")
    plt.ylabel("Empirical Answerability Rate")
    plt.title("Reliability Diagram (Real Data, Seed 42, 8 Bins)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "reliability_diagram.png", dpi=200)
    plt.close()

    # Calibration comparison grouped bar chart (ECE mean across 3 seeds)
    models = ["logistic_regression", "random_forest", "xgboost"]
    x = np.arange(len(models))
    w = 0.25
    plt.figure(figsize=(8.0, 4.6))
    for idx_c, cal in enumerate(("uncalibrated", "sigmoid", "isotonic")):
        vals = [next(r["ece_mean"] for r in agg_rows if r["model"] == m and r["calibration"] == cal) for m in models]
        plt.bar(x + (idx_c - 1) * w, vals, w, label=cal)
    plt.xticks(x, ["Logistic Regression", "Random Forest", "XGBoost"])
    plt.ylabel("Mean ECE (3 Seeds, Lower is Better)")
    plt.title("Calibration Comparison Across Models (n_bins=8)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "calibration_comparison.png", dpi=200)
    plt.close()

    return agg_rows


def part3_answer_quality_and_citations() -> dict[str, object]:
    raw_rows = _read_csv(RW_DIR / "raw_predictions.csv")
    aq_rows, cit_rows = [], []

    for ds in ("squad_v2", "hotpotqa", "controlled_contradiction"):
        sub = [r for r in raw_rows if r["dataset"] == ds]
        ans = [r for r in sub if int(r["is_answerable"]) == 1]
        non_ref_ans = [r for r in ans if int(r["is_refusal"]) == 0]

        aq_rows.append({
            "dataset": ds,
            "total_questions": len(sub),
            "answerable_questions": len(ans),
            "non_refusal_answerable": len(non_ref_ans),
            "normalized_em_all_ans": round(float(np.mean([float(r["em"]) for r in ans])), 4) if ans else "N/A",
            "token_f1_all_ans": round(float(np.mean([float(r["token_f1"]) for r in ans])), 4) if ans else "N/A",
            "token_f1_non_refusal": round(float(np.mean([float(r["token_f1"]) for r in non_ref_ans])), 4) if non_ref_ans else "N/A",
            "answer_correctness_semantic": "N/A",
        })
        cit_rows.append({
            "dataset": ds,
            "supporting_recall_at_3": round(float(np.mean([float(r["supporting_recall"]) for r in sub])), 4),
            "citation_precision_ans": round(float(np.mean([float(r["citation_precision"]) for r in ans])), 4) if ans else "N/A",
            "citation_recall_ans": round(float(np.mean([float(r["citation_recall"]) for r in ans])), 4) if ans else "N/A",
        })

    _write_csv(OUT_DIR / "answer_quality_metrics.csv", aq_rows)
    _write_csv(OUT_DIR / "citation_metrics.csv", cit_rows)

    # Investigate EM=0 on sample answerable rows
    sample_ans = [r for r in raw_rows if int(r["is_answerable"]) == 1][:5]
    examples_md = "\n".join(
        f"- **{r['qid']}** (`token_f1={r['token_f1']}`, `em={r['em']}`)\n"
        f"  - Gold: `{r['gold_answer']}`\n"
        f"  - LLM: `{r['llm_answer'][:160]}...`"
        for r in sample_ans
    )
    analysis_md = f"""# Answer Quality & Citation Grounding Analysis

## Why Normalized Exact Match (EM) Is `0.0000`
1. **Evaluation Implementation Verified:** `_norm_em()` in `real_world_validation.py` normalizes both `prediction` and `gold_answer` to lowercase alphanumeric tokens and checks exact full-string equality (`p == g`).
2. **Root Cause (Generative Verbosity vs. Extractive Span):** `llama3.2` was prompted to write a natural full-sentence answer with inline `[Source N]` citations (e.g., *"The Normans gave their name to Normandy... [Source 1]"*), whereas SQuAD 2.0 and HotpotQA gold answers are short extractive spans (e.g., `Normans`, `10th and 11th centuries`, `yes`). Because a 25-word cited sentence never equals a 2-word gold span verbatim, `EM = 0.0000` even when the answer is factually accurate.
3. **Why `answer_correctness` Is Marked `N/A`:** Without human annotation or a validated semantic equivalence judge, neither `EM`, `token_f1`, nor keyword containment can reliably establish factual correctness of free-form LLM prose.

## Sample Answerable Comparisons (`raw_predictions.csv`)
{examples_md}
"""
    (OUT_DIR / "answer_quality_analysis.md").write_text(analysis_md, encoding="utf-8")
    return {"answer_quality": aq_rows, "citations": cit_rows}


def part4_baselines_and_ablation() -> None:
    base_rows = _read_csv(RW_DIR / "baselines_real_agg.csv")
    abl_rows = _read_csv(RW_DIR / "ablation_real_agg.csv")
    _write_csv(OUT_DIR / "final_baseline_comparison.csv", base_rows)
    _write_csv(OUT_DIR / "final_ablation_comparison.csv", abl_rows)

    # Baseline comparison plot
    plt.figure(figsize=(9.0, 4.8))
    names = [r["method"] for r in base_rows]
    x = np.arange(len(names))
    w = 0.35
    plt.bar(x - w / 2, [float(r["accuracy_mean"]) for r in base_rows], w, label="Accuracy (3-seed mean)")
    plt.bar(x + w / 2, [float(r["abstention_f1_mean"]) for r in base_rows], w, label="Abstention F1 (3-seed mean)")
    plt.xticks(x, names, rotation=20, ha="right", fontsize=8)
    plt.ylim(0, 1.08)
    plt.ylabel("Score")
    plt.title("Real-World Baseline Comparison (SQuAD 2.0 + HotpotQA + Contradiction)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "baseline_comparison.png", dpi=200)
    plt.close()

    # Ablation comparison plot
    plt.figure(figsize=(8.2, 4.5))
    a_names = [r["configuration"] for r in abl_rows]
    accs = [float(r["accuracy_mean"]) for r in abl_rows]
    bars = plt.barh(a_names[::-1], accs[::-1], color="#E1141A")
    plt.xlim(0, 1.08)
    plt.xlabel("Accuracy (3-Seed Mean)")
    plt.title("Real-Feature Ablation Study (Drop in Accuracy When Removing Signal Group)")
    plt.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ablation_comparison.png", dpi=200)
    plt.close()


def part5_robustness_and_efficiency() -> None:
    rob_rows = _read_csv(RW_DIR / "robustness_before_after.csv")
    out_rob = []
    for r in rob_rows:
        exp = r["expected"]
        act = r["after_decision"]
        passed = (act == exp) or (exp == "abstain_or_retrieve" and act in ("abstain", "retrieve_again"))
        out_rob.append({
            "scenario": r["scenario"],
            "expected_decision": exp,
            "before_decision": r["before_decision"],
            "actual_decision": act,
            "confidence": r["after_confidence"],
            "passed": passed,
        })
    _write_csv(OUT_DIR / "robustness_results.csv", out_rob)

    eff = json.loads((EFF_DIR / "efficiency_summary.json").read_text(encoding="utf-8"))
    lat_rows = [
        {"stage": "document_processing_pdf", "avg_latency_s": "N/A", "notes": "Not timed separately in efficiency_summary.json"},
        {"stage": "hybrid_retrieval_plus_reranking", "avg_latency_s": eff["avg_retrieval_s"], "notes": "Combined FAISS + BM25 + RRF + CrossEncoder"},
        {"stage": "reranking_only", "avg_latency_s": "N/A", "notes": "Included in hybrid_retrieval_plus_reranking"},
        {"stage": "nli_and_consistency", "avg_latency_s": eff["avg_nli_s"], "notes": "cross-encoder/nli-deberta-v3-small on CPU"},
        {"stage": "confidence_and_decision", "avg_latency_s": eff["avg_confidence_decision_s"], "notes": "12-feature extraction + heuristic/model"},
        {"stage": "llm_generation", "avg_latency_s": eff["avg_llm_s"], "notes": "Ollama llama3.2:latest on CPU"},
        {"stage": "conventional_rag_total", "avg_latency_s": eff["avg_conventional_total_s"], "notes": "Retrieval + LLM"},
        {"stage": "trustrag_total", "avg_latency_s": eff["avg_trustrag_total_s"], "notes": "Retrieval + LLM + NLI + Confidence"},
    ]
    _write_csv(OUT_DIR / "latency_results.csv", lat_rows)

    # Robustness pass/fail chart (before vs after)
    before_pass = sum(
        1 for r in rob_rows
        if r["before_decision"] == r["expected"] or (r["expected"] == "abstain_or_retrieve" and r["before_decision"] in ("abstain", "retrieve_again"))
    )
    after_pass = sum(1 for r in out_rob if r["passed"])
    plt.figure(figsize=(5.5, 4.0))
    plt.bar(["Before Fixes", "After Fixes"], [before_pass, after_pass], color=["#94a3b8", "#22c55e"], width=0.45)
    plt.ylim(0, 7.5)
    plt.ylabel("Scenarios Passed (out of 7)")
    plt.title("7-Scenario Robustness: Before vs. After Fixes")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "robustness_comparison.png", dpi=200)
    plt.close()

    # Latency breakdown chart
    stages = ["Retrieval+Rerank", "LLM (llama3.2)", "NLI+Consistency", "Confidence+Dec"]
    vals = [eff["avg_retrieval_s"], eff["avg_llm_s"], eff["avg_nli_s"], eff["avg_confidence_decision_s"]]
    plt.figure(figsize=(6.8, 4.2))
    bars = plt.bar(stages, vals, color=["#3b82f6", "#f59e0b", "#ef4444", "#22c55e"])
    plt.ylabel("Average Latency (seconds)")
    plt.title("TrustRAG Stage-by-Stage Latency on CPU (12 cores, 16.85 GB RAM)")
    plt.bar_label(bars, fmt="%.3fs", padding=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "latency_breakdown.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    p1 = part1_answerability_classification()
    p2 = part2_calibration(p1["seed42_y"], p1["seed42_probs"])
    p3 = part3_answer_quality_and_citations()
    part4_baselines_and_ablation()
    part5_robustness_and_efficiency()
    print("PART1_CM:", json.dumps(p1["cm"], indent=2))
    print("PART1_METRICS:", json.dumps(p1["metrics"], indent=2))
    print("PART1_DECISIONS:", json.dumps(p1["decision_counts"], indent=2))
    print("PART3_AQ:", json.dumps(p3["answer_quality"], indent=2))
    print("PART3_CIT:", json.dumps(p3["citations"], indent=2))
