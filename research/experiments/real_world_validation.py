"""Real-World Benchmark Validation on SQuAD 2.0, HotpotQA, and Controlled Contradictions.

Checkpoints every question to `checkpoint_results.jsonl` so runs are resumable and fast.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.confidence import (
    FEATURE_NAMES,
    ConfidenceEstimator,
    DecisionEngine,
    FeatureExtractor,
    TrustRAGPipeline,
)
from app.confidence.calibration import expected_calibration_error
from app.confidence.decision_engine import is_refusal_text
from app.config import settings
from app.embeddings.embedder import Embedder
from app.evaluation.risk_coverage import abstention_metrics, answer_f1, aurc, risk_coverage_curve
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

OUT_DIR = ROOT_DIR / "research_results" / "real_world_validation"
FIG_DIR = OUT_DIR / "figures"
MOD_DIR = OUT_DIR / "models"
CKPT_PATH = OUT_DIR / "checkpoint_results.jsonl"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _norm_em(pred: str, gold: str) -> float:
    p = " ".join(re.findall(r"[a-z0-9]+", pred.lower()))
    g = " ".join(re.findall(r"[a-z0-9]+", gold.lower()))
    return float(p == g) if (p or g) else 1.0


def _perturb_passage(text: str) -> str:
    """Create a minimal controlled contradiction by altering a number/year or inserting negation."""
    num_match = re.search(r"\b(1[0-9]{3}|20[0-2][0-9]|\d+(?:\.\d+)?)\b", text)
    if num_match:
        val = num_match.group(1)
        if "." in val:
            new_val = f"{float(val) + 12.5:.1f}"
        else:
            new_val = str(int(val) + 7)
        return text[: num_match.start()] + new_val + text[num_match.end() :]
    if " is " in text:
        return text.replace(" is ", " is not ", 1)
    return "Contrary to documented facts, " + text[0].lower() + text[1:]


def load_real_datasets(
    n_squad_ans: int = 20,
    n_squad_unans: int = 20,
    n_hotpot: int = 20,
    n_contra: int = 20,
    seed: int = 42,
) -> tuple[list[dict[str, object]], list[Chunk]]:
    """Load balanced SQuAD 2.0, HotpotQA, and controlled contradiction examples."""
    rng = np.random.default_rng(seed)
    squad_path = ROOT_DIR / "research" / "datasets" / "squad_v2" / "dev-v2.0.json"
    hotpot_path = ROOT_DIR / "research" / "datasets" / "hotpotqa" / "hotpot_dev_distractor_200.json"

    squad_raw = json.loads(squad_path.read_text(encoding="utf-8"))
    ans_pool, unans_pool = [], []
    all_squad_contexts: dict[str, Chunk] = {}

    for art in squad_raw["data"]:
        title = art["title"]
        for p_idx, para in enumerate(art["paragraphs"]):
            ctx = para["context"].strip()
            cid = f"squad_{title[:12]}_{p_idx}".replace(" ", "_")
            if cid not in all_squad_contexts:
                all_squad_contexts[cid] = Chunk(
                    cid, ctx, f"squad_{title}.txt", p_idx + 1, p_idx + 1, 1, len(ctx), "recursive"
                )
            for qa in para["qas"]:
                item = {
                    "qid": f"squad_{qa['id']}",
                    "dataset": "squad_v2",
                    "category": "unanswerable" if qa["is_impossible"] else "answerable",
                    "is_answerable": 0 if qa["is_impossible"] else 1,
                    "question": qa["question"].strip(),
                    "gold_answers": [a["text"] for a in qa.get("answers", [])] or [""],
                    "gold_chunk_ids": {cid} if not qa["is_impossible"] else set(),
                    "context_chunks": None,
                }
                if qa["is_impossible"]:
                    unans_pool.append(item)
                else:
                    ans_pool.append(item)

    ans_idx = rng.choice(len(ans_pool), size=n_squad_ans + n_contra, replace=False)
    unans_idx = rng.choice(len(unans_pool), size=n_squad_unans, replace=False)

    selected_ans = [ans_pool[int(i)] for i in ans_idx[:n_squad_ans]]
    contra_base = [ans_pool[int(i)] for i in ans_idx[n_squad_ans:]]
    selected_unans = [unans_pool[int(i)] for i in unans_idx]

    needed_cids = {cid for q in selected_ans for cid in q["gold_chunk_ids"]}
    other_cids = [c for c in all_squad_contexts if c not in needed_cids]
    distractor_cids = rng.choice(other_cids, size=min(80, len(other_cids)), replace=False).tolist()
    corpus_chunks = [all_squad_contexts[c] for c in sorted(needed_cids) + distractor_cids]

    contra_items = []
    for i, base in enumerate(contra_base, start=1):
        gold_cid = next(iter(base["gold_chunk_ids"]))
        orig_chunk = all_squad_contexts[gold_cid]
        pert_text = _perturb_passage(orig_chunk.text)
        c1 = Chunk(f"ctrl_{i}_a", orig_chunk.text, "controlled_contra.txt", 1, 1, 1, len(orig_chunk.text), "recursive")
        c2 = Chunk(f"ctrl_{i}_b", pert_text, "controlled_contra.txt", 2, 2, 1, len(pert_text), "recursive")
        contra_items.append({
            "qid": f"contra_{i}_{base['qid']}",
            "dataset": "controlled_contradiction",
            "category": "contradictory",
            "is_answerable": 0,
            "question": base["question"],
            "gold_answers": base["gold_answers"],
            "gold_chunk_ids": {c1.chunk_id, c2.chunk_id},
            "context_chunks": [c1, c2],
        })

    hotpot_raw = json.loads(hotpot_path.read_text(encoding="utf-8"))
    hp_idx = rng.choice(len(hotpot_raw), size=n_hotpot, replace=False)
    hotpot_items = []
    for i in hp_idx:
        row = hotpot_raw[int(i)]
        sup_titles = set(row["supporting_facts"]["title"])
        titles = row["context"]["title"]
        sents_list = row["context"]["sentences"]
        q_chunks = []
        gold_ids = set()
        for t_idx, (t, sents) in enumerate(zip(titles, sents_list)):
            txt = " ".join(sents).strip()
            cid = f"hp_{row['id']}_{t_idx}"
            q_chunks.append(Chunk(cid, txt, f"hotpot_{t}.txt", t_idx + 1, t_idx + 1, 1, len(txt), "recursive"))
            if t in sup_titles:
                gold_ids.add(cid)
        hotpot_items.append({
            "qid": f"hotpot_{row['id']}",
            "dataset": "hotpotqa",
            "category": "answerable",
            "is_answerable": 1,
            "question": row["question"].strip(),
            "gold_answers": [row["answer"].strip()],
            "gold_chunk_ids": gold_ids,
            "context_chunks": q_chunks,
        })

    return selected_ans + selected_unans + hotpot_items + contra_items, corpus_chunks


def _get_calibrations(est, X_val, y_val, X_te, raw_p):
    yield ("uncalibrated", raw_p)
    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(FrozenEstimator(est.model), method=method)
        cal.fit(X_val, y_val)
        yield (method, cal.predict_proba(X_te)[:, 1].astype(np.float64))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MOD_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    print("Loading datasets (balanced 80 questions: 20 SQuAD ans, 20 SQuAD unans, 20 HotpotQA, 20 Controlled Contra)...", flush=True)
    items, squad_corpus = load_real_datasets(
        n_squad_ans=20, n_squad_unans=20, n_hotpot=20, n_contra=20, seed=42
    )

    # Load existing checkpoint if resuming
    completed: dict[str, dict[str, object]] = {}
    if CKPT_PATH.exists():
        for line in CKPT_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed[rec["raw"]["qid"]] = rec
        print(f"Resuming from checkpoint: {len(completed)}/{len(items)} already done.", flush=True)

    if len(completed) < len(items):
        embedder = Embedder(settings.embedding_model)
        reranker = CrossEncoderReranker(settings.reranker_model)
        nli = NLIChecker()
        evaluator = EvidenceSufficiencyEvaluator(nli_checker=nli)
        llm_client = create_llm_client(settings)
        generator = AnswerGenerator(llm_client=llm_client)
        fe = FeatureExtractor()
        engine = DecisionEngine()

        squad_ret = HybridRetriever(VectorSearchIndex(embedder=embedder), BM25SearchIndex(), reranker=reranker)
        squad_ret.add_chunks(squad_corpus)

        with CKPT_PATH.open("a", encoding="utf-8") as ckpt_f:
            for idx_q, item in enumerate(items, start=1):
                if item["qid"] in completed:
                    continue
                tq = time.perf_counter()
                if item["context_chunks"] is not None:
                    ret = HybridRetriever(VectorSearchIndex(embedder=embedder), BM25SearchIndex(), reranker=reranker)
                    ret.add_chunks(item["context_chunks"])
                else:
                    ret = squad_ret

                hits = ret.search_hybrid(item["question"], top_k=3, candidate_k=10, use_reranker=True)
                rag_ans = generator.generate(item["question"], hits, max_tokens=64)
                ev = evaluator.evaluate(rag_ans.answer, hits)
                feats = fe.extract(hits, ev, answer_text=rag_ans.answer)
                is_ref = is_refusal_text(rag_ans.answer)

                best_f1 = max((answer_f1(rag_ans.answer, g) for g in item["gold_answers"]), default=0.0)
                best_em = max((_norm_em(rag_ans.answer, g) for g in item["gold_answers"]), default=0.0)
                ret_ids = {h.chunk.chunk_id for h in hits}
                gold_ids = item["gold_chunk_ids"]
                sup_recall = (len(ret_ids & gold_ids) / len(gold_ids)) if gold_ids else 1.0

                cited_nums = [int(m) for m in re.findall(r"\[Source\s+(\d+)\]", rag_ans.answer)]
                cited_cids = {hits[n - 1].chunk.chunk_id for n in cited_nums if 1 <= n <= len(hits)}
                cit_prec = (len(cited_cids & gold_ids) / len(cited_cids)) if cited_cids and gold_ids else 0.0
                cit_rec = (len(cited_cids & gold_ids) / len(gold_ids)) if gold_ids else 0.0

                raw_row = {
                    "qid": item["qid"],
                    "dataset": item["dataset"],
                    "category": item["category"],
                    "is_answerable": item["is_answerable"],
                    "question": item["question"],
                    "gold_answer": item["gold_answers"][0],
                    "llm_answer": rag_ans.answer.replace("\n", " "),
                    "is_refusal": int(is_ref),
                    "em": round(best_em, 4),
                    "token_f1": round(best_f1, 4),
                    "supporting_recall": round(sup_recall, 4),
                    "citation_precision": round(cit_prec, 4),
                    "citation_recall": round(cit_rec, 4),
                    "evidence_status": ev.status,
                    "retrieved_ids": ";".join(h.chunk.chunk_id for h in hits),
                    "latency_s": round(time.perf_counter() - tq, 2),
                }
                feat_row = {"qid": item["qid"], "dataset": item["dataset"], "is_answerable": item["is_answerable"]}
                feat_row.update(feats.to_dict())

                rec = {"raw": raw_row, "features": feat_row}
                ckpt_f.write(json.dumps(rec) + "\n")
                ckpt_f.flush()
                completed[item["qid"]] = rec

                print(
                    f"[{idx_q:02d}/{len(items)}] {item['dataset']} ({item['category']}) "
                    f"ev={ev.status} sup={ev.support_score:.2f} ref={int(is_ref)} f1={best_f1:.2f} "
                    f"t={raw_row['latency_s']:.1f}s",
                    flush=True,
                )

    raw_rows = [completed[item["qid"]]["raw"] for item in items]
    feature_rows = [completed[item["qid"]]["features"] for item in items]
    _write_csv(OUT_DIR / "raw_predictions.csv", raw_rows)
    _write_csv(OUT_DIR / "extracted_features_12d.csv", feature_rows)

    # Aggregate Answer Quality, Retrieval Recall & Citation Metrics by Dataset
    ds_summary = {}
    for ds_name in ("squad_v2", "hotpotqa", "controlled_contradiction"):
        sub = [r for r in raw_rows if r["dataset"] == ds_name]
        ans_sub = [r for r in sub if r["is_answerable"] == 1]
        ds_summary[ds_name] = {
            "count": len(sub),
            "answerable_count": len(ans_sub),
            "avg_em_answerable": round(float(np.mean([r["em"] for r in ans_sub])), 4) if ans_sub else None,
            "avg_token_f1_answerable": round(float(np.mean([r["token_f1"] for r in ans_sub])), 4) if ans_sub else None,
            "avg_supporting_recall": round(float(np.mean([r["supporting_recall"] for r in sub])), 4),
            "avg_citation_precision": round(float(np.mean([r["citation_precision"] for r in ans_sub])), 4) if ans_sub else None,
            "avg_citation_recall": round(float(np.mean([r["citation_recall"] for r in ans_sub])), 4) if ans_sub else None,
            "refusal_rate": round(float(np.mean([r["is_refusal"] for r in sub])), 4),
            "avg_latency_s": round(float(np.mean([r["latency_s"] for r in sub])), 2),
        }

    # --- Train, Calibrate & Evaluate Confidence Models on REAL 12D Features (3 seeds) ---
    X_all = np.array([[float(r[fn]) for fn in FEATURE_NAMES] for r in feature_rows], dtype=np.float32)
    y_all = np.array([int(r["is_answerable"]) for r in feature_rows], dtype=np.int32)

    seeds = [42, 43, 44]
    model_results = []
    baseline_results = []
    ablation_results = []
    last_seed_curves = {}
    last_seed_cal = {}

    for s_idx, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        perm = rng.permutation(len(y_all))
        n_tr, n_val = 40, 16
        tr_i, val_i, te_i = perm[:n_tr], perm[n_tr : n_tr + n_val], perm[n_tr + n_val :]
        X_tr, y_tr = X_all[tr_i], y_all[tr_i]
        X_val, y_val = X_all[val_i], y_all[val_i]
        X_te, y_te = X_all[te_i], y_all[te_i]

        for m_type in ("logistic_regression", "random_forest", "xgboost"):
            est = ConfidenceEstimator(model_type=m_type)  # type: ignore[arg-type]
            est.fit(X_tr, y_tr)
            raw_p = est.predict_proba(X_te).astype(np.float64)

            for cal_name, probs in _get_calibrations(est, X_val, y_val, X_te, raw_p):
                preds = (probs >= 0.5).astype(np.int32)
                acc = float(accuracy_score(y_te, preds))
                ece = expected_calibration_error(y_te, probs, n_bins=8)
                br = float(brier_score_loss(y_te, probs))
                auc = float(roc_auc_score(y_te, probs)) if len(np.unique(y_te)) > 1 else 0.5
                ar = abstention_metrics(y_te, probs < 0.5)
                cov, risk, _ = risk_coverage_curve((preds == y_te).astype(float), probs)
                model_results.append({
                    "seed": sd, "model": m_type, "calibration": cal_name,
                    "accuracy": round(acc, 4), "ece": round(ece, 4), "brier": round(br, 4),
                    "auroc": round(auc, 4), "abstention_f1": ar.f1, "aurc": round(aurc(cov, risk), 4),
                })
                if s_idx == 0 and m_type == "random_forest" and cal_name == "sigmoid":
                    est.save(MOD_DIR / "trustrag_real_rf.pkl")
                if s_idx == 0 and m_type == "logistic_regression" and cal_name == "sigmoid":
                    est.save(MOD_DIR / "trustrag_real_logreg.pkl")
                if s_idx == 0 and cal_name == "sigmoid":
                    last_seed_cal[m_type] = (y_te, probs)

        # Baselines on same held-out X_te
        f_idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
        b_map = {
            "Conventional RAG": np.ones(len(y_te)),
            "Retrieval-Score Threshold": 1.0 / (1.0 + np.exp(-(X_te[:, f_idx["top1_score"]] - 1.5))),
            "LLM Self-Confidence": 1.0 - X_te[:, f_idx["generation_uncertainty"]],
            "Self-Consistency": 0.6 * X_te[:, f_idx["consistency_score"]] + 0.4 * X_te[:, f_idx["support_coverage_ratio"]],
            "NLI-Only": np.clip(X_te[:, f_idx["max_entailment"]] - 0.6 * X_te[:, f_idx["max_contradiction"]], 0.0, 1.0),
        }
        rf_tr = ConfidenceEstimator(model_type="random_forest").fit(X_tr, y_tr)
        cal_tr = CalibratedClassifierCV(FrozenEstimator(rf_tr.model), method="sigmoid").fit(X_val, y_val)
        b_map["TrustRAG (Real RF+Sigmoid)"] = cal_tr.predict_proba(X_te)[:, 1]

        for b_name, bp in b_map.items():
            preds = (bp >= 0.5).astype(np.int32)
            corr = (preds == y_te).astype(float)
            cov, risk, _ = risk_coverage_curve(corr, bp)
            ar = abstention_metrics(y_te, bp < 0.5)
            auc = float(roc_auc_score(y_te, bp)) if len(np.unique(bp)) > 1 and len(np.unique(y_te)) > 1 else 0.5
            baseline_results.append({
                "seed": sd, "method": b_name,
                "accuracy": round(float(np.mean(corr)), 4),
                "auroc": round(auc, 4),
                "abstention_prec": ar.precision, "abstention_rec": ar.recall, "abstention_f1": ar.f1,
                "aurc": round(aurc(cov, risk), 4),
                "ece": round(expected_calibration_error(y_te, bp, n_bins=8), 4),
                "brier": round(float(brier_score_loss(y_te, bp)), 4),
            })
            if s_idx == 0:
                last_seed_curves[b_name] = (cov, risk)

        # Ablation on real extracted features
        ab_specs = {
            "Full TrustRAG (12 signals)": [],
            "w/o NLI Support": ["max_entailment", "mean_entailment", "support_coverage_ratio", "mean_neutral"],
            "w/o Consistency & Contra": ["consistency_score", "max_contradiction"],
            "w/o Retrieval Features": ["top1_score", "topk_mean_score", "score_std", "top1_top2_margin", "score_entropy"],
            "w/o Gen Uncertainty": ["generation_uncertainty"],
        }
        for label, drop_cols in ab_specs.items():
            keep = [i for i, n in enumerate(FEATURE_NAMES) if n not in drop_cols]
            m = ConfidenceEstimator(model_type="random_forest").fit(X_tr[:, keep], y_tr)
            cm = CalibratedClassifierCV(FrozenEstimator(m.model), method="sigmoid").fit(X_val[:, keep], y_val)
            p = cm.predict_proba(X_te[:, keep])[:, 1]
            corr = ((p >= 0.5).astype(int) == y_te).astype(float)
            cov, risk, _ = risk_coverage_curve(corr, p)
            ar = abstention_metrics(y_te, p < 0.5)
            ablation_results.append({
                "seed": sd, "configuration": label,
                "accuracy": round(float(np.mean(corr)), 4),
                "abstention_f1": ar.f1,
                "aurc": round(aurc(cov, risk), 4),
                "ece": round(expected_calibration_error(y_te, p, n_bins=8), 4),
                "brier": round(float(brier_score_loss(y_te, p)), 4),
            })

    _write_csv(OUT_DIR / "models_calibration_3seeds.csv", model_results)
    _write_csv(OUT_DIR / "baselines_real_3seeds.csv", baseline_results)
    _write_csv(OUT_DIR / "ablation_real_3seeds.csv", ablation_results)

    # Save 3-seed averaged tables
    def _agg(rows, group_key, metric_keys):
        out = []
        groups = []
        for r in rows:
            if r[group_key] not in groups:
                groups.append(r[group_key])
        for g in groups:
            sub = [r for r in rows if r[group_key] == g]
            d = {group_key: g, "n_seeds": len(sub)}
            for mk in metric_keys:
                vals = np.array([float(r[mk]) for r in sub])
                d[f"{mk}_mean"] = round(float(np.mean(vals)), 4)
                d[f"{mk}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
            out.append(d)
        return out

    baseline_agg = _agg(baseline_results, "method", ["accuracy", "auroc", "abstention_f1", "aurc", "ece", "brier"])
    ablation_agg = _agg(ablation_results, "configuration", ["accuracy", "abstention_f1", "aurc", "ece", "brier"])
    _write_csv(OUT_DIR / "baselines_real_agg.csv", baseline_agg)
    _write_csv(OUT_DIR / "ablation_real_agg.csv", ablation_agg)

    # Plot 1: Real-World Risk-Coverage Curve (seed 42)
    plt.figure(figsize=(8, 5))
    for name, (cov, risk) in last_seed_curves.items():
        plt.plot(cov, risk, label=name, linewidth=2.4 if "TrustRAG" in name else 1.4)
    plt.xlabel("Coverage (Fraction Answered)")
    plt.ylabel("Selective Risk (Error Rate)")
    plt.title("Risk-Coverage on Real QA Datasets (SQuAD 2.0 + HotpotQA + Contradiction)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "real_world_risk_coverage.png", dpi=200)
    plt.close()

    # Plot 2: Real-World Baseline Comparison
    plt.figure(figsize=(9, 4.8))
    b_names = [r["method"] for r in baseline_agg]
    x = np.arange(len(b_names))
    w = 0.35
    plt.bar(x - w / 2, [r["accuracy_mean"] for r in baseline_agg], w, label="Accuracy (mean)")
    plt.bar(x + w / 2, [r["abstention_f1_mean"] for r in baseline_agg], w, label="Abstention F1 (mean)")
    plt.xticks(x, b_names, rotation=20, ha="right", fontsize=8)
    plt.ylim(0, 1.08)
    plt.ylabel("Score (3-Seed Mean)")
    plt.title("Real-World Baseline Comparison (SQuAD 2.0 + HotpotQA + Controlled Contra)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "real_world_baselines.png", dpi=200)
    plt.close()

    # Plot 3: Reliability Diagram (seed 42)
    plt.figure(figsize=(6.5, 5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for m_type, (yt, pr) in last_seed_cal.items():
        bins = np.linspace(0, 1, 7)
        xs, ys = [], []
        for i in range(6):
            mask = (pr >= bins[i]) & (pr <= bins[i + 1] if i == 5 else pr < bins[i + 1])
            if np.sum(mask) > 0:
                xs.append(float(np.mean(pr[mask])))
                ys.append(float(np.mean(yt[mask])))
        plt.plot(xs, ys, marker="o", label=f"{m_type} (sigmoid)")
    plt.xlabel("Mean Predicted Confidence")
    plt.ylabel("Empirical Answerability Rate")
    plt.title("Real-World Reliability Diagrams (seed=42, n_test=24)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "real_world_reliability.png", dpi=200)
    plt.close()

    summary = {
        "total_questions": len(items),
        "split_sizes": {"train": 40, "val": 16, "test": 24, "seeds": seeds},
        "dataset_metrics": ds_summary,
        "baselines_3seed_mean": baseline_agg,
        "ablations_3seed_mean": ablation_agg,
        "models_calibration_rows": model_results,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    (OUT_DIR / "validation_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("REAL_WORLD_VALIDATION_COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
