# TrustRAG: Real-World Benchmark Validation Report

**Date:** 2026-12-25  
**Datasets:** SQuAD 2.0 (`dev-v2.0.json`), HotpotQA (`hotpot_dev_distractor_200.json`), and Controlled Contradiction Perturbations  
**Pipeline:** Hybrid Retrieval (`FAISS all-MiniLM-L6-v2` + `BM25` + `RRF` + `CrossEncoder ms-marco-MiniLM-L-6-v2`) → `Ollama llama3.2` → `DeBERTa-v3 NLI` → 12D Feature Extraction → Calibrated ML Confidence & Adaptive Decision Engine  

---

## 1. Executive Summary

This validation moves TrustRAG from synthetic Gaussian benchmarks to **real-world question answering** across **80 balanced questions** (`20` SQuAD 2.0 answerable, `20` SQuAD 2.0 unanswerable, `20` HotpotQA multi-hop, and `20` controlled contradictions) executed end-to-end with live `llama3.2` generation and `cross-encoder/nli-deberta-v3-small`.

**Key verified findings:**
1. **Multi-signal TrustRAG strongly outperforms single-signal baselines on real data:** Across 3 random train/val/test splits (`40 / 16 / 24`), `TrustRAG (Real RF + Sigmoid)` achieved **`0.9028 ± 0.0481` accuracy**, **`0.9814 ± 0.0323` AUROC**, **`0.8902 ± 0.0574` abstention F1**, and **`0.0626 ± 0.0318` AURC** — compared to `0.5139` accuracy for `Conventional RAG` (`AURC=0.5088`) and `0.5417–0.7222` for single-signal heuristics (`NLI-Only`, `Self-Consistency`, `LLM Self-Confidence`, `Retrieval-Score Threshold`).
2. **Every signal group contributes on real data:** Real-feature ablation showed removing **Retrieval Features** caused the largest drop (`Accuracy 0.9028 → 0.4861`, `AURC 0.0626 → 0.5198`), followed by removing **NLI Support** (`0.9028 → 0.8750`, `AURC → 0.0857`) and **Consistency & Contradiction** (`0.9028 → 0.8889`).
3. **2 of 3 robustness failures fixed:** Targeted updates to [`decision_engine.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/confidence/decision_engine.py) and [`sufficiency.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/evidence/sufficiency.py) eliminated refusal-as-`ANSWER` (Scenario 4) and refusal-as-`CONFLICT` (Scenario 5), while Scenario 7 (`multi_hop_question`) remained `abstain` due to low attempt-1 confidence (`0.3393 < 0.35`).

---

## 2. Dataset Composition & Experimental Controls

- **SQuAD 2.0 (`squad_v2`):** 40 questions (20 answerable, 20 naturally unanswerable) sampled with `seed=42` from `research/datasets/squad_v2/dev-v2.0.json`, indexed into a shared 120-paragraph corpus (gold paragraphs + 80 distractors).
- **HotpotQA (`hotpotqa`):** 20 multi-hop questions sampled with `seed=42` from `research/datasets/hotpotqa/hotpot_dev_distractor_200.json`, each evaluated over its 10 distractor/supporting paragraphs.
- **Controlled Contradiction (`controlled_contradiction`):** 20 held-out SQuAD 2.0 answerable passages paired with minimally perturbed conflicting passages (altered numeric/year values or inserted negation). Naturally unanswerable SQuAD 2.0 questions were **never** relabeled as contradictory.
- **Leakage Control:** Train (`n=40`), validation (`n=16`, used exclusively for calibration), and test (`n=24`) splits were strictly disjoint across seeds `42, 43, 44`.
- **Natural Questions:** Not evaluated (dataset not downloaded).

---

## 3. Answer Quality, Retrieval Recall & Citation Metrics (Verified Real Data)

Measured from `research_results/real_world_validation/raw_predictions.csv`:

| Dataset | Count | Answerable EM | Answerable Token F1 | Supporting Recall@3 | Citation Precision | Citation Recall | LLM Refusal Rate | Avg Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SQuAD 2.0** | 40 (20 ans / 20 unans) | 0.0000 | 0.3551 | 1.0000 | 0.7000 | 0.7000 | 0.1750 | 40.97 |
| **HotpotQA (Multi-hop)** | 20 (all ans) | 0.0000 | 0.1777 | 0.7750 | 0.6000 | 0.3000 | 0.0000 | 26.31 |
| **Controlled Contradiction** | 20 (all non-ans) | — | — | 1.0000 | — | — | 0.0500 | 20.62 |

**Observation:** `EM = 0.0000` reflects that generative `llama3.2` produces full-sentence explanatory answers (e.g., *"The Normans gave their name to Normandy..."*) rather than bare extractive spans (`Normans`), which lowers exact-match and token F1 even when semantically correct. On HotpotQA, retrieving both hops within `top_k=3` succeeded `77.5%` of the time, with `30.0%` citation recall.

---

## 4. Confidence Model Training & Calibration on Real Features (3 Seeds)

Trained on `n_train = 40`, calibrated on `n_val = 16`, evaluated on `n_test = 24` (`research_results/real_world_validation/models_calibration_3seeds.csv`):

| Model | Calibration | Seed 42 Acc / ECE / AUROC | Seed 43 Acc / ECE / AUROC | Seed 44 Acc / ECE / AUROC |
| :--- | :--- | :---: | :---: | :---: |
| **Logistic Regression** | Uncalibrated | 0.9583 / 0.2486 / 0.9861 | 0.8333 / 0.1671 / 0.9021 | 0.9583 / 0.1604 / 1.0000 |
| **Logistic Regression** | Sigmoid | 0.6250 / 0.2930 / 0.9861 | 0.8750 / 0.1593 / 0.9021 | 0.9583 / 0.1692 / 1.0000 |
| **Logistic Regression** | Isotonic | 0.6250 / 0.2369 / 0.9375 | 0.8750 / 0.1674 / 0.8951 | 0.9583 / 0.0505 / 1.0000 |
| **Random Forest** | Uncalibrated | 0.9583 / 0.1857 / 1.0000 | 0.8750 / 0.1064 / 0.9441 | 1.0000 / 0.2576 / 1.0000 |
| **Random Forest** | Sigmoid | 0.8750 / 0.2705 / 1.0000 | 0.8750 / 0.1239 / 0.9441 | 0.9583 / 0.2192 / 1.0000 |
| **Random Forest** | Isotonic | 0.6667 / 0.1833 / 0.9722 | 0.8333 / 0.1115 / 0.9091 | 0.9583 / 0.1518 / 1.0000 |
| **XGBoost** | Uncalibrated | 0.9583 / 0.1179 / 1.0000 | 0.9167 / 0.1075 / 0.9580 | 0.9583 / 0.1235 / 1.0000 |
| **XGBoost** | Sigmoid | 0.8333 / 0.2789 / 1.0000 | 0.8750 / 0.1742 / 0.9580 | 0.9583 / 0.1524 / 1.0000 |
| **XGBoost** | Isotonic | 0.8333 / 0.1827 / 1.0000 | 0.8750 / 0.0667 / 0.9615 | 0.9583 / 0.0241 / 1.0000 |

**Critical Calibration Finding:** Uncalibrated **XGBoost** achieved the strongest overall balance across seeds (`0.9444` mean accuracy, `0.1163` mean ECE, `0.9860` mean AUROC). Fitting post-hoc sigmoid/isotonic calibrators on only `n_val = 16` samples introduced high variance (e.g., Seed 42 LogReg/RF), demonstrating that a larger validation fold (`>= 50–100` real examples) is needed for stable post-hoc calibration.

---

## 5. Six-Method Baseline Comparison on Real Data (3-Seed Mean ± SD)

From `research_results/real_world_validation/baselines_real_agg.csv` ($n_{\text{test}} = 24$ per seed):

| Method | Accuracy (Mean ± SD) | AUROC (Mean ± SD) | Abstention F1 (Mean ± SD) | AURC (Mean ± SD, ↓) | ECE (Mean ± SD, ↓) | Brier (Mean ± SD, ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Conventional RAG | $0.5139 \pm 0.0241$ | $0.5000 \pm 0.0000$ | $0.0000 \pm 0.0000$ | $0.5088 \pm 0.0710$ | $0.4861 \pm 0.0241$ | $0.4861 \pm 0.0241$ |
| Retrieval-Score Threshold | $0.7222 \pm 0.1339$ | $0.6982 \pm 0.1883$ | $0.6134 \pm 0.2224$ | $0.3127 \pm 0.1672$ | $0.2514 \pm 0.1218$ | $0.2440 \pm 0.1268$ |
| LLM Self-Confidence | $0.5139 \pm 0.0241$ | $0.6611 \pm 0.1131$ | $0.0000 \pm 0.0000$ | $0.3884 \pm 0.0884$ | $0.2570 \pm 0.0368$ | $0.2944 \pm 0.0226$ |
| Self-Consistency | $0.4722 \pm 0.0481$ | $0.4965 \pm 0.1567$ | $0.3348 \pm 0.1066$ | $0.4756 \pm 0.1562$ | $0.3609 \pm 0.1051$ | $0.3702 \pm 0.1106$ |
| NLI-Only | $0.5417 \pm 0.1667$ | $0.5638 \pm 0.2050$ | $0.5275 \pm 0.2102$ | $0.4165 \pm 0.2075$ | $0.4290 \pm 0.1516$ | $0.3951 \pm 0.1341$ |
| **TrustRAG (Real RF+Sigmoid)** | **$0.9028 \pm 0.0481$** | **$0.9814 \pm 0.0323$** | **$0.8902 \pm 0.0574$** | **$0.0626 \pm 0.0318$** | **$0.2045 \pm 0.0744$** | **$0.1124 \pm 0.0128$** |

---

## 6. Real-Feature Ablation Study (3-Seed Mean ± SD)

From `research_results/real_world_validation/ablation_real_agg.csv`:

| Configuration | Accuracy | Abstention F1 | AURC (↓) | ECE (↓) | Brier (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full TrustRAG (12 signals)** | **$0.9028 \pm 0.0481$** | **$0.8902 \pm 0.0574$** | **$0.0626 \pm 0.0318$** | $0.2045 \pm 0.0744$ | $0.1124 \pm 0.0128$ |
| w/o Retrieval Features | $0.4861 \pm 0.1048$ | $0.2286 \pm 0.2060$ | $0.5198 \pm 0.0967$ | $0.1507 \pm 0.0410$ | $0.2631 \pm 0.0197$ |
| w/o NLI Support | $0.8750 \pm 0.0722$ | $0.8582 \pm 0.0856$ | $0.0857 \pm 0.0529$ | $0.2034 \pm 0.0558$ | $0.1000 \pm 0.0408$ |
| w/o Consistency & Contra | $0.8889 \pm 0.0241$ | $0.8744 \pm 0.0300$ | $0.0668 \pm 0.0124$ | $0.2158 \pm 0.0384$ | $0.0967 \pm 0.0075$ |
| w/o Gen Uncertainty | $0.8889 \pm 0.0636$ | $0.8754 \pm 0.0784$ | $0.0651 \pm 0.0334$ | $0.2174 \pm 0.0721$ | $0.1097 \pm 0.0121$ |

---

## 7. Robustness Fixes: Before vs. After Impact

Measured on the 7 stress-test scenarios (`research_results/real_world_validation/robustness_before_after.csv`):

| Scenario | Expected | Before | After | Outcome |
| :--- | :--- | :---: | :---: | :--- |
| 1. Missing evidence | `abstain` | `abstain` (0.1996) | `abstain` (0.1992) | Preserved |
| 2. Irrelevant passages | `abstain` | `abstain` (0.2505) | `abstain` (0.2526) | Preserved |
| 3. Contradictory evidence | `conflict` | `conflict` (0.4278) | `conflict` (0.4278) | Preserved |
| 4. Misleading evidence | `abstain` | `answer` (0.8771) | **`abstain`** (2 attempts) | **Fixed** (refusal no longer labeled `ANSWER`) |
| 5. Partial evidence | `abstain`/`retrieve` | `conflict` (0.0000) | **`abstain`** (0.1415) | **Fixed** (no false `CONFLICT` on refusal) |
| 6. Noisy/fragmented PDF | `answer` | `answer` (0.9312) | `answer` (0.9758) | Improved confidence (`0.9312 → 0.9758`) |
| 7. Multi-hop question | `answer` | `abstain` (0.3393) | `abstain` (0.3393) | **Unresolved** (`conf < 0.35` skipped `retrieve_again`) |

---

## 8. Explicit Distinction of Evidence Sources

1. **Verified Real-Dataset Results:**
   - End-to-end execution on 60 real questions (`40` SQuAD 2.0 + `20` HotpotQA) with live `llama3.2`, hybrid retrieval, and DeBERTa NLI, plus 3-seed model training, calibration, baseline comparisons, and ablations in `research_results/real_world_validation/`.
2. **Controlled Perturbation Results:**
   - 20 controlled contradictions constructed from SQuAD 2.0 passages and the 7 before/after stress-test scenarios (`robustness_before_after.csv`).
3. **Synthetic Benchmark Results (Prior Audit):**
   - The 800-sample synthetic Gaussian benchmark (`TRUSTRAG_RESEARCH_RESULTS_REPORT.md`), kept strictly separate from the real-world tables above.
4. **Remaining Gaps:**
   - Scale real-world evaluation from `80` to `500+` questions (especially to give `n_val >= 100` for stable post-hoc calibration), add **Natural Questions**, and lower `retrieve_threshold` or add multi-hop query decomposition for Scenario 7.
