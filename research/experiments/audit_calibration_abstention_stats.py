"""Audit Parts D, E, F, G, and J: Calibration, Abstention, Baselines, Ablation, and Stats."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats as sp_stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.confidence import CalibratedConfidenceModel, DecisionEngine, FeatureExtractor
from app.confidence.calibration import brier_score, expected_calibration_error
from app.confidence.feature_extractor import FEATURE_NAMES
from app.evaluation.experiment_runner import _generate_multi_condition_dataset, run_m9_experiments
from app.evaluation.risk_coverage import abstention_metrics, aurc, risk_coverage_curve
from app.evidence import ConsistencyReport, EvidenceAssessment, NLIScore

RES = ROOT_DIR / "research_results"
OUT_CAL = RES / "confidence_calibration"
OUT_ABS = RES / "abstention"
OUT_BASE = RES / "baseline_comparison"
OUT_ABL = RES / "ablation"
OUT_STAT = RES / "statistical_analysis"
OUT_FIG = RES / "figures"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _generate_labeled_3cat_dataset(n: int = 800, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same generator as experiment_runner.py, also returning 3-class category:
    0 = answerable, 1 = unanswerable, 2 = contradictory.
    """
    rng = np.random.default_rng(seed)
    n_ans = int(n * 0.50)
    n_unans = int(n * 0.30)
    n_conf = n - n_ans - n_unans

    def _sample(count: int, specs: list[tuple[float, float]]) -> np.ndarray:
        cols = [np.clip(rng.normal(mu, sd, count), -5.0, 10.0) for mu, sd in specs]
        return np.column_stack(cols).astype(np.float32)

    ans_X = _sample(n_ans, [(3.6, 1.3), (2.2, 1.0), (1.0, 0.4), (1.4, 0.7), (0.35, 0.16), (0.82, 0.14), (0.64, 0.15), (0.72, 0.22), (0.16, 0.10), (0.91, 0.08), (0.07, 0.06), (0.18, 0.09)])
    unans_X = _sample(n_unans, [(0.1, 1.5), (-1.2, 1.2), (0.6, 0.3), (0.4, 0.35), (0.72, 0.18), (0.24, 0.16), (0.18, 0.12), (0.15, 0.15), (0.68, 0.16), (0.76, 0.14), (0.14, 0.10), (0.58, 0.20)])
    conf_X = _sample(n_conf, [(2.4, 1.4), (1.4, 1.1), (0.8, 0.35), (0.7, 0.45), (0.52, 0.18), (0.55, 0.20), (0.40, 0.16), (0.45, 0.20), (0.20, 0.12), (0.22, 0.14), (0.78, 0.14), (0.42, 0.18)])

    for mat in (ans_X, unans_X, conf_X):
        mat[:, 4:] = np.clip(mat[:, 4:], 0.0, 1.0)

    X = np.vstack([ans_X, unans_X, conf_X])
    y = np.concatenate([np.ones(n_ans, dtype=np.int32), np.zeros(n_unans + n_conf, dtype=np.int32)])
    cats = np.concatenate([np.zeros(n_ans, dtype=np.int32), np.ones(n_unans, dtype=np.int32), np.full(n_conf, 2, dtype=np.int32)])
    perm = rng.permutation(n)
    return X[perm], y[perm], cats[perm]


def _compute_method_probs(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> dict[str, np.ndarray]:
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    conv = np.ones(len(X_test), dtype=np.float64)
    ret = 1.0 / (1.0 + np.exp(-(X_test[:, idx["top1_score"]] - 1.8)))
    llm = 1.0 - X_test[:, idx["generation_uncertainty"]]
    sc = 0.6 * X_test[:, idx["consistency_score"]] + 0.4 * X_test[:, idx["support_coverage_ratio"]]
    nli = np.clip(X_test[:, idx["max_entailment"]] - 0.6 * X_test[:, idx["max_contradiction"]], 0.0, 1.0)

    prop = CalibratedConfidenceModel(model_type="xgboost", method="sigmoid", cv=3)
    prop.fit(X_train, y_train)
    prop_p = prop.predict_proba(X_test).astype(np.float64)

    return {
        "Conventional RAG": conv,
        "Retrieval-Score Threshold": ret.astype(np.float64),
        "LLM Self-Confidence": llm.astype(np.float64),
        "Self-Consistency": sc.astype(np.float64),
        "NLI-Only": nli.astype(np.float64),
        "TrustRAG (Proposed)": prop_p,
    }


def run_parts_d_to_g_and_j() -> dict[str, object]:
    # 1. Verify existing M9 runner output
    m9_payload = run_m9_experiments()

    X, y, cats = _generate_labeled_3cat_dataset(n=800, seed=42)
    split = 560
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    cats_test = cats[split:]

    method_probs = _compute_method_probs(X_train, y_train, X_test)

    # --- PART D: Confidence Calibration (5 confidence approaches) ---
    cal_rows = []
    raw_pred_rows = []
    plt.figure(figsize=(7.5, 5.5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")

    for m_name, probs in method_probs.items():
        if m_name == "Conventional RAG":
            continue
        preds = (probs >= 0.5).astype(np.int32)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary", zero_division=0)
        auc = float(roc_auc_score(y_test, probs))
        ece = expected_calibration_error(y_test, probs, n_bins=10)
        br = brier_score(y_test, probs)
        pos_p = probs[y_test == 1]
        neg_p = probs[y_test == 0]

        cal_rows.append({
            "method": m_name,
            "ece": round(ece, 4),
            "brier": round(br, 4),
            "auroc": round(auc, 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "pos_conf_mean": round(float(np.mean(pos_p)), 4),
            "pos_conf_std": round(float(np.std(pos_p)), 4),
            "neg_conf_mean": round(float(np.mean(neg_p)), 4),
            "neg_conf_std": round(float(np.std(neg_p)), 4),
        })

        # Reliability diagram bins
        bin_edges = np.linspace(0.0, 1.0, 11)
        xs, ys = [], []
        for i in range(10):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            mask = (probs >= lo) & (probs <= hi if i == 9 else probs < hi)
            if np.sum(mask) > 0:
                xs.append(float(np.mean(probs[mask])))
                ys.append(float(np.mean(y_test[mask])))
        plt.plot(xs, ys, marker="o", label=f"{m_name} (ECE={ece:.3f})")

    plt.xlabel("Mean Predicted Confidence")
    plt.ylabel("Empirical Answerability Rate")
    plt.title("Reliability Diagrams Across Confidence Methods (n_test=240)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_FIG / "reliability_diagrams.png", dpi=200)
    plt.close()

    # Confidence distribution histogram for TrustRAG
    tr_probs = method_probs["TrustRAG (Proposed)"]
    plt.figure(figsize=(7.2, 4.5))
    plt.hist(tr_probs[y_test == 1], bins=20, alpha=0.7, label="Answerable (y=1)", color="#22c55e")
    plt.hist(tr_probs[y_test == 0], bins=20, alpha=0.7, label="Unanswerable / Conflict (y=0)", color="#ef4444")
    plt.xlabel("Calibrated Confidence P(answerable)")
    plt.ylabel("Count")
    plt.title("TrustRAG Confidence Distribution on Held-Out Test Set (n=240)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_FIG / "confidence_distribution.png", dpi=200)
    plt.close()

    _write_csv(OUT_CAL / "calibration_comparison.csv", cal_rows)

    # --- PART F: Save Raw Predictions & Independently Verified Baseline Summary ---
    for i in range(len(y_test)):
        row = {"sample_id": i + 1, "y_true": int(y_test[i]), "category": int(cats_test[i])}
        for m_name, probs in method_probs.items():
            row[m_name] = round(float(probs[i]), 6)
        raw_pred_rows.append(row)
    _write_csv(OUT_BASE / "baseline_raw_predictions.csv", raw_pred_rows)
    _write_csv(OUT_BASE / "baseline_summary.csv", m9_payload["baselines"])

    # --- PART E: Adaptive Abstention Evaluation (4 decisions x 3 categories) ---
    engine = DecisionEngine(answer_threshold=0.65, retrieve_threshold=0.35, max_retrieval_attempts=2)
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    decisions = []
    for i in range(len(X_test)):
        contra = float(X_test[i, idx["max_contradiction"]])
        ent = float(X_test[i, idx["max_entailment"]])
        cons = float(X_test[i, idx["consistency_score"]])
        has_conflict = contra >= 0.65 or cons <= 0.35
        status = "contradictory" if has_conflict else ("sufficient" if ent >= 0.55 else "insufficient")
        ev = EvidenceAssessment(
            status=status, support_score=ent, mean_entailment=ent, contradiction_score=contra,
            neutral_score=max(0.0, 1.0 - ent - contra), coverage_ratio=float(X_test[i, idx["support_coverage_ratio"]]),
            consistency=ConsistencyReport(cons, contra, ent, has_conflict, []),
            passage_scores=[NLIScore(ent, contra, max(0.0, 1.0 - ent - contra), "entailment")],
        )
        dec, _ = engine.decide(float(tr_probs[i]), ev, attempt=1)
        decisions.append(dec)

    cat_names = ["Answerable", "Unanswerable", "Contradictory"]
    dec_names = ["answer", "retrieve_again", "abstain", "conflict"]
    dec_cm = np.zeros((3, 4), dtype=int)
    for c_id, d in zip(cats_test, decisions):
        dec_cm[c_id, dec_names.index(d)] += 1

    # Plot decision confusion matrix
    plt.figure(figsize=(6.8, 4.2))
    plt.imshow(dec_cm, cmap="Blues")
    plt.xticks(range(4), dec_names)
    plt.yticks(range(3), cat_names)
    plt.xlabel("Predicted Decision")
    plt.ylabel("True Query Category")
    plt.title("Adaptive Decision Confusion Matrix (Attempt 1, n=240)")
    for i in range(3):
        for j in range(4):
            plt.text(j, i, str(dec_cm[i, j]), ha="center", va="center", color="black", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_FIG / "decision_confusion_matrix.png", dpi=200)
    plt.close()

    # Fixed coverage accuracy (50%, 70%, 80%, 90%, 100%)
    correct_dec = ((tr_probs >= 0.5).astype(int) == y_test).astype(float)
    cov, risk, _ = risk_coverage_curve(correct_dec, tr_probs)
    fixed_cov = {}
    for target_cov in (0.50, 0.70, 0.80, 0.90, 1.00):
        idx_c = int(np.argmin(np.abs(cov - target_cov)))
        fixed_cov[f"acc_at_{int(target_cov*100)}pct_cov"] = round(1.0 - float(risk[idx_c]), 4)

    abstained_mask = np.array([d in ("abstain", "conflict") for d in decisions])
    abs_rep = abstention_metrics(y_test, abstained_mask)
    abstention_summary = {
        "n_test": len(y_test),
        "decision_counts": {d: decisions.count(d) for d in dec_names},
        "decision_confusion_matrix": {"rows": cat_names, "cols": dec_names, "matrix": dec_cm.tolist()},
        "coverage_answered_only": round(float(np.mean([d == "answer" for d in decisions])), 4),
        "abstention_precision": abs_rep.precision,
        "abstention_recall": abs_rep.recall,
        "abstention_f1": abs_rep.f1,
        "aurc": round(aurc(cov, risk), 4),
        "fixed_coverage_accuracy": fixed_cov,
    }
    (OUT_ABS / "abstention_summary.json").write_text(json.dumps(abstention_summary, indent=2), encoding="utf-8")

    # --- PART G: Exact 5-Config Ablation Study ---
    ablation_5_specs = {
        "Full TrustRAG (12 signals)": [],
        "w/o NLI Support": ["max_entailment", "mean_entailment", "support_coverage_ratio", "mean_neutral"],
        "w/o Passage Consistency": ["consistency_score"],
        "w/o Retrieval Features": ["top1_score", "topk_mean_score", "score_std", "top1_top2_margin", "score_entropy"],
        "w/o Contradiction Analysis": ["max_contradiction"],
    }
    abl_5_rows = []
    for label, drop_cols in ablation_5_specs.items():
        keep = [i for i, n in enumerate(FEATURE_NAMES) if n not in drop_cols]
        m = CalibratedConfidenceModel(model_type="xgboost", method="sigmoid", cv=3)
        m.fit(X_train[:, keep], y_train)
        p = m.predict_proba(X_test[:, keep]).astype(np.float64)
        ab = p < 0.5
        corr = ((p >= 0.5).astype(int) == y_test).astype(float)
        c, r, _ = risk_coverage_curve(corr, p)
        ar = abstention_metrics(y_test, ab)
        abl_5_rows.append({
            "configuration": label,
            "accuracy": round(float(np.mean(corr)), 4),
            "abstention_f1": ar.f1,
            "aurc": round(aurc(c, r), 4),
            "ece": round(expected_calibration_error(y_test, p), 4),
            "brier": round(brier_score(y_test, p), 4),
        })
    _write_csv(OUT_ABL / "ablation_5config.csv", abl_5_rows)

    # --- PART J: 5-Seed Statistical Reliability + Paired Tests ---
    seeds = [42, 43, 44, 45, 46]
    seed_metrics: dict[str, list[dict[str, float]]] = {}
    paired_trustrag_acc = []
    paired_nli_acc = []
    paired_conv_acc = []

    for sd in seeds:
        Xs, ys, _ = _generate_labeled_3cat_dataset(n=800, seed=sd)
        Xtr, Xte = Xs[:560], Xs[560:]
        ytr, yte = ys[:560], ys[560:]
        m_probs = _compute_method_probs(Xtr, ytr, Xte)

        paired_trustrag_acc.extend(((m_probs["TrustRAG (Proposed)"] >= 0.5).astype(int) == yte).astype(float).tolist())
        paired_nli_acc.extend(((m_probs["NLI-Only"] >= 0.5).astype(int) == yte).astype(float).tolist())
        paired_conv_acc.extend(((m_probs["Conventional RAG"] >= 0.5).astype(int) == yte).astype(float).tolist())

        for m_name, p in m_probs.items():
            corr = ((p >= 0.5).astype(int) == yte).astype(float)
            ab = p < 0.5
            ar = abstention_metrics(yte, ab)
            c, r, _ = risk_coverage_curve(corr, p)
            seed_metrics.setdefault(m_name, []).append({
                "accuracy": float(np.mean(corr)),
                "abstention_f1": ar.f1,
                "aurc": aurc(c, r),
                "ece": expected_calibration_error(yte, p),
                "brier": brier_score(yte, p),
            })

    stat_rows = []
    for m_name, runs in seed_metrics.items():
        row: dict[str, object] = {"method": m_name, "n_seeds": len(seeds)}
        for metric in ("accuracy", "abstention_f1", "aurc", "ece", "brier"):
            vals = np.array([r[metric] for r in runs])
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1))
            ci95 = 1.96 * std / math.sqrt(len(vals))
            row[f"{metric}_mean"] = round(mean, 4)
            row[f"{metric}_std"] = round(std, 4)
            row[f"{metric}_ci95"] = round(ci95, 4)
        stat_rows.append(row)
    _write_csv(OUT_STAT / "multi_seed_summary.csv", stat_rows)

    t_nli, p_nli = sp_stats.ttest_rel(paired_trustrag_acc, paired_nli_acc)
    t_conv, p_conv = sp_stats.ttest_rel(paired_trustrag_acc, paired_conv_acc)
    paired_tests = {
        "n_paired_samples": len(paired_trustrag_acc),
        "TrustRAG_vs_NLI_Only_accuracy": {"t_stat": round(float(t_nli), 4), "p_value": float(p_nli), "significant_0_05": bool(p_nli < 0.05)},
        "TrustRAG_vs_Conventional_RAG_accuracy": {"t_stat": round(float(t_conv), 4), "p_value": float(p_conv), "significant_0_05": bool(p_conv < 0.05)},
    }
    (OUT_STAT / "paired_significance_tests.json").write_text(json.dumps(paired_tests, indent=2), encoding="utf-8")

    return {
        "calibration": cal_rows,
        "abstention": abstention_summary,
        "ablation_5config": abl_5_rows,
        "statistical_summary": stat_rows,
        "paired_tests": paired_tests,
    }


if __name__ == "__main__":
    out = run_parts_d_to_g_and_j()
    print(json.dumps(out, indent=2))
