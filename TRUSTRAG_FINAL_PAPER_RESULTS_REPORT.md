# TrustRAG: A Multi-Signal Evidence Sufficiency Framework for Calibrated Abstention in Retrieval-Augmented Generation — Final Paper Results Report

**Package Directory:** `research_results/final_paper_results/`  
**Extraction Script:** [`research/experiments/extract_final_paper_results.py`](file:///d:/.antigravity-ide/TrustRAG/research/experiments/extract_final_paper_results.py)  

---

## 1. Executive Summary

This report consolidates **only real-world validation, controlled robustness, and measured CPU efficiency results** for the paper *"TrustRAG: A Multi-Signal Evidence Sufficiency Framework for Calibrated Abstention in Retrieval-Augmented Generation."* All synthetic Gaussian benchmark numbers from earlier development milestones are excluded from the primary paper tables.

- **Real-World Multi-Signal Gain (3 seeds, $n_{\text{test}}=24$ per seed):** `TrustRAG (Real RF + Sigmoid)` achieved **`0.9028 ± 0.0481` accuracy**, **`0.9814 ± 0.0323` AUROC**, **`0.8902 ± 0.0574` abstention F1**, and **`0.0626 ± 0.0318` AURC**, outperforming `Conventional RAG` (`0.5139` accuracy, `0.5088` AURC) and all single-signal baselines (`0.4722–0.7222` accuracy).
- **Ablation Proof:** Removing **Retrieval Features** caused the largest drop (`0.9028 → 0.4861` accuracy, `AURC 0.0626 → 0.5198`), followed by removing **NLI Support** (`0.9028 → 0.8750`, `AURC → 0.0857`).
- **Critical Caveats for Submission:** Small validation/test splits (`n_val=16`, `n_test=24`), generative vs. extractive `EM=0.0000`, `N/A` semantic answer correctness (requires human/LLM-judge annotation), and `6/7` robustness pass rate (multi-hop Scenario 7 still abstains).

---

## 2. Dataset and Experimental Setup

- **Source Files:** `research_results/real_world_validation/raw_predictions.csv`, `extracted_features_12d.csv`, `validation_metadata.json`.
- **Dataset Composition ($N = 80$ questions, balanced 40 answerable / 40 non-answerable):**
  - **SQuAD 2.0 (`dev-v2.0.json`):** 20 answerable + 20 naturally unanswerable questions over a 120-paragraph corpus.
  - **HotpotQA (`hotpot_dev_distractor_200.json`):** 20 multi-hop questions over 10 context paragraphs each.
  - **Controlled Contradiction:** 20 SQuAD 2.0 passages paired with minimally perturbed conflicting passages (never conflated with naturally unanswerable SQuAD 2.0 questions).
- **Splits & Seeds:** Disjoint `train=40`, `val=16`, `test=24` across seeds `42, 43, 44`.
- **Models & Hardware:** `all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `cross-encoder/nli-deberta-v3-small`, `Ollama llama3.2:latest` on 12-core Intel CPU, 16.85 GB RAM (`CUDA: False`).

---

## 3. Answerability Classification

- **Source Files:** `answerability_confusion_matrix.csv`, `answerability_metrics.csv`, `answerability_confusion_matrix.png` (recalculated from `seed=42` saved `trustrag_real_rf.pkl` calibrated on `n_val=16` and evaluated on `n_test=24`, without retraining).
- **Mapping Rule:**
  1. **Probabilistic Threshold ($\ge 0.50$):** Maps every test example unambiguously (`P >= 0.50` → Answerable `1`, `P < 0.50` → Unanswerable `0`).
  2. **4-Way `DecisionEngine` Mapping:** `ANSWER` → `1`, `ABSTAIN` & `CONFLICT` → `0`; `RETRIEVE_AGAIN` is an intermediate/deferred action (`n=7` on Attempt 1) and is reported **separately** rather than forced into TP/TN/FP/FN.

### Confusion Matrices ($n_{\text{test}} = 24$, Seed 42)
- **Probabilistic Threshold (`0.50`, $n=24$):** `TP = 12`, `TN = 9`, `FP = 3`, `FN = 0` (`n_ambiguous = 0`).
- **`DecisionEngine` Unambiguous (`n=17`, Attempt 1):** `TP = 5`, `TN = 7`, `FP = 0`, `FN = 5`; **Deferred (`RETRIEVE_AGAIN`):** `7` (`answer=5`, `abstain=4`, `conflict=8`, `retrieve_again=7`).

### Classification Metrics (Probabilistic Threshold `0.50`, Seed 42)

| Scope | Accuracy | Precision | Recall | F1-Score | Specificity | Balanced Accuracy | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | 0.8750 | 0.8000 | 1.0000 | 0.8889 | 0.7500 | 0.8750 | 24 |
| **Answerable (Class 1)** | 0.8750 | 0.8000 | 1.0000 | 0.8889 | 0.7500 | 0.8750 | 12 |
| **Unanswerable (Class 0)** | 0.8750 | 1.0000 | 0.7500 | 0.8571 | 1.0000 | 0.8750 | 12 |

---

## 4. Confidence Calibration

- **Source Files:** `calibration_metrics.csv` (aggregated from `models_calibration_3seeds.csv`), `reliability_diagram.png`, `calibration_comparison.png`.
- **ECE Calculation:** Uniform binning with **`n_bins = 8`** (`expected_calibration_error` in `backend/app/confidence/calibration.py`), $\text{ECE} = \sum_{b=1}^{8} \frac{|B_b|}{n} |\text{acc}(B_b) - \text{conf}(B_b)|$.

| Model | Calibration | Accuracy (Mean ± SD) | ECE (Mean ± SD, ↓) | Brier (Mean ± SD, ↓) | AUROC (Mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | Uncalibrated | $0.9166 \pm 0.0722$ | $0.1920 \pm 0.0491$ | $0.0903 \pm 0.0423$ | $0.9627 \pm 0.0530$ |
| Logistic Regression | Sigmoid | $0.8194 \pm 0.1735$ | $0.2072 \pm 0.0745$ | $0.1135 \pm 0.0574$ | $0.9627 \pm 0.0530$ |
| Logistic Regression | Isotonic | $0.8194 \pm 0.1735$ | $0.1516 \pm 0.0942$ | $0.1104 \pm 0.0724$ | $0.9442 \pm 0.0528$ |
| Random Forest | Uncalibrated | $0.9444 \pm 0.0636$ | $0.1832 \pm 0.0756$ | $0.0840 \pm 0.0152$ | $0.9814 \pm 0.0323$ |
| Random Forest | Sigmoid | $0.9028 \pm 0.0481$ | $0.2045 \pm 0.0744$ | $0.1124 \pm 0.0128$ | $0.9814 \pm 0.0323$ |
| Random Forest | Isotonic | $0.8194 \pm 0.1463$ | $0.1489 \pm 0.0360$ | $0.1067 \pm 0.0357$ | $0.9604 \pm 0.0466$ |
| XGBoost | Uncalibrated | $0.9444 \pm 0.0240$ | $0.1163 \pm 0.0081$ | $0.0442 \pm 0.0282$ | $0.9860 \pm 0.0242$ |
| XGBoost | Sigmoid | $0.8889 \pm 0.0636$ | $0.2018 \pm 0.0676$ | $0.0852 \pm 0.0424$ | $0.9860 \pm 0.0242$ |
| XGBoost | Isotonic | $0.8889 \pm 0.0636$ | $0.0912 \pm 0.0821$ | $0.0568 \pm 0.0380$ | $0.9872 \pm 0.0222$ |

- **Model Selection Policy:** Model selection must be performed via validation-set or cross-validation Brier/ECE/AUROC (not test-set scores). Because `n_val = 16` is too small for stable post-hoc sigmoid/isotonic fitting (which increased variance), uncalibrated `XGBoost` or CV-calibrated `XGBoost` is the principled candidate when validation data is scarce.

---

## 5. Answer Quality and Citation Grounding

- **Source Files:** `answer_quality_metrics.csv`, `citation_metrics.csv`, `answer_quality_analysis.md` (computed from `raw_predictions.csv`).

| Dataset | Total | Answerable | Non-Refusal Ans | Norm. EM | Token F1 (All Ans) | Token F1 (Non-Refusal) | Supporting Recall@3 | Citation Prec | Citation Rec | Semantic Correctness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SQuAD 2.0** | 40 | 20 | 19 | 0.0000 | 0.3551 | 0.3641 | 1.0000 | 0.7000 | 0.7000 | `N/A` |
| **HotpotQA** | 20 | 20 | 20 | 0.0000 | 0.1777 | 0.1777 | 0.7750 | 0.6000 | 0.3000 | `N/A` |
| **Controlled Contra** | 20 | 0 | 0 | `N/A` | `N/A` | `N/A` | 1.0000 | `N/A` | `N/A` | `N/A` |

- **Why `EM = 0.0000`:** Verified `_norm_em()` in `real_world_validation.py` is implemented correctly (exact normalized string match). `EM = 0.0000` occurs because `llama3.2` generates full-sentence cited answers whereas SQuAD 2.0 / HotpotQA gold answers are short extractive spans.
- **Why Semantic Correctness is `N/A`:** Free-form LLM answers cannot be reliably judged as factually correct via EM, token F1, or keyword containment without human or validated judge annotation.

---

## 6. Baseline Comparison (Real Data, 3-Seed Mean ± SD)

- **Source Files:** `final_baseline_comparison.csv`, `baseline_comparison.png` (from `baselines_real_agg.csv`).

| Method | Accuracy | AUROC | Abstention F1 | AURC (↓) | ECE (↓) | Brier (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Conventional RAG | $0.5139 \pm 0.0241$ | $0.5000 \pm 0.0000$ | $0.0000 \pm 0.0000$ | $0.5088 \pm 0.0710$ | $0.4861 \pm 0.0241$ | $0.4861 \pm 0.0241$ |
| Retrieval-Score Threshold | $0.7222 \pm 0.1339$ | $0.6982 \pm 0.1883$ | $0.6134 \pm 0.2224$ | $0.3127 \pm 0.1672$ | $0.2514 \pm 0.1218$ | $0.2440 \pm 0.1268$ |
| LLM Self-Confidence | $0.5139 \pm 0.0241$ | $0.6611 \pm 0.1131$ | $0.0000 \pm 0.0000$ | $0.3884 \pm 0.0884$ | $0.2570 \pm 0.0368$ | $0.2944 \pm 0.0226$ |
| Self-Consistency | $0.4722 \pm 0.0481$ | $0.4965 \pm 0.1567$ | $0.3348 \pm 0.1066$ | $0.4756 \pm 0.1562$ | $0.3609 \pm 0.1051$ | $0.3702 \pm 0.1106$ |
| NLI-Only | $0.5417 \pm 0.1667$ | $0.5638 \pm 0.2050$ | $0.5275 \pm 0.2102$ | $0.4165 \pm 0.2075$ | $0.4290 \pm 0.1516$ | $0.3951 \pm 0.1341$ |
| **TrustRAG (Real RF+Sigmoid)** | **$0.9028 \pm 0.0481$** | **$0.9814 \pm 0.0323$** | **$0.8902 \pm 0.0574$** | **$0.0626 \pm 0.0318$** | **$0.2045 \pm 0.0744$** | **$0.1124 \pm 0.0128$** |

---

## 7. Ablation Study (Real Data, 3-Seed Mean ± SD)

- **Source Files:** `final_ablation_comparison.csv`, `ablation_comparison.png` (from `ablation_real_agg.csv`).

| Configuration | Accuracy | Abstention F1 | AURC (↓) | ECE (↓) | Brier (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full TrustRAG (12 signals)** | **$0.9028 \pm 0.0481$** | **$0.8902 \pm 0.0574$** | **$0.0626 \pm 0.0318$** | $0.2045 \pm 0.0744$ | $0.1124 \pm 0.0128$ |
| w/o Retrieval Features | $0.4861 \pm 0.1048$ | $0.2286 \pm 0.2060$ | $0.5198 \pm 0.0967$ | $0.1507 \pm 0.0410$ | $0.2631 \pm 0.0197$ |
| w/o NLI Support | $0.8750 \pm 0.0722$ | $0.8582 \pm 0.0856$ | $0.0857 \pm 0.0529$ | $0.2034 \pm 0.0558$ | $0.1000 \pm 0.0408$ |
| w/o Consistency & Contra | $0.8889 \pm 0.0241$ | $0.8744 \pm 0.0300$ | $0.0668 \pm 0.0124$ | $0.2158 \pm 0.0384$ | $0.0967 \pm 0.0075$ |
| w/o Gen Uncertainty | $0.8889 \pm 0.0636$ | $0.8754 \pm 0.0784$ | $0.0651 \pm 0.0334$ | $0.2174 \pm 0.0721$ | $0.1097 \pm 0.0121$ |

**Contribution Ranking:** Retrieval features contribute most (`-0.4167` accuracy when removed), followed by NLI support (`-0.0278`), with Consistency/Contradiction and Generation Uncertainty providing complementary gains (`-0.0139` each).

---

## 8. Robustness Evaluation

- **Source Files:** `robustness_results.csv`, `robustness_comparison.png` (from `robustness_before_after.csv`).

| Scenario | Expected | Before | After | Confidence | Passed |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1. Missing evidence | `abstain` | `abstain` | `abstain` | 0.1992 | True |
| 2. Irrelevant passages | `abstain` | `abstain` | `abstain` | 0.2526 | True |
| 3. Contradictory evidence | `conflict` | `conflict` | `conflict` | 0.4278 | True |
| 4. Misleading evidence | `abstain` | `answer` | **`abstain`** | 0.8771 | True |
| 5. Partial evidence | `abstain_or_retrieve` | `conflict` | **`abstain`** | 0.1415 | True |
| 6. Noisy/fragmented PDF | `answer` | `answer` | `answer` | 0.9758 | True |
| 7. Multi-hop question | `answer` | `abstain` | `abstain` | 0.3393 | **False** |

---

## 9. Computational Efficiency

- **Source Files:** `latency_results.csv`, `latency_breakdown.png` (from `efficiency_summary.json`, CPU-only, 12 cores, 16.85 GB RAM, `1522.91 MB` RSS).

| Stage | Average Latency (s) | Notes |
| :--- | :---: | :--- |
| Document processing (PDF) | `N/A` | Not timed separately |
| Hybrid retrieval + reranking | 0.9073 | Combined FAISS + BM25 + RRF + CrossEncoder |
| Reranking only | `N/A` | Included in retrieval + reranking above |
| NLI + consistency | 27.3585 | `nli-deberta-v3-small` on CPU |
| Confidence + decision | 0.000695 | 12D feature extraction + scoring |
| LLM generation (`llama3.2`) | 12.3219 | Local Ollama on CPU |
| **Conventional RAG Total** | **13.2292** | Retrieval + LLM |
| **TrustRAG Total** | **40.5884** | Retrieval + LLM + NLI + Confidence |

---

## 10. Verified Findings

1. Multi-signal fusion (`TrustRAG`) substantially outperforms every single-signal baseline on real SQuAD 2.0 + HotpotQA + Controlled Contradiction data (`0.9028` vs. `0.4722–0.7222` accuracy; `0.9814` AUROC).
2. Retrieval features and NLI support are the two strongest drivers of real-world answerability detection.
3. Explicit refusal detection and separating claim-vs-chunk contradiction from cross-passage conflict resolved 2 of 3 robustness failure modes (`6/7` passing).

---

## 11. Limitations and Unresolved Issues

1. **Sample Size:** 80 total real/controlled questions (`n_val=16`, `n_test=24`) yields high calibration variance under post-hoc sigmoid/isotonic fitting.
2. **Semantic Answer Correctness (`N/A`):** `EM=0.0000` due to generative verbosity; factual accuracy of generated prose requires human or validated judge evaluation.
3. **Multi-Hop Scenario 7:** Attempt-1 confidence (`0.3393`) fell below `retrieve_threshold` (`0.35`), skipping second-pass retrieval.
4. **CPU Latency:** Sentence-level NLI adds `27.36 s` average latency on CPU without GPU acceleration.

---

## 12. Recommended Tables and Figures for the Paper

- **Tables:**
  1. `final_baseline_comparison.csv` (Main 6-method comparison on real data)
  2. `final_ablation_comparison.csv` (5-config real-feature ablation)
  3. `calibration_metrics.csv` (3-model × 3-calibration comparison)
  4. `answer_quality_metrics.csv` + `citation_metrics.csv` (Answer & grounding quality)
  5. `robustness_results.csv` + `latency_results.csv` (Stress-test & efficiency)
- **Figures (`research_results/final_paper_results/`):**
  - `baseline_comparison.png`, `ablation_comparison.png`, `reliability_diagram.png`, `calibration_comparison.png`, `answerability_confusion_matrix.png`, `robustness_comparison.png`, `latency_breakdown.png` (plus `real_world_risk_coverage.png` in `research_results/real_world_validation/figures/`).
