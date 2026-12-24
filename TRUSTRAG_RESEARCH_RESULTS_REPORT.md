# TrustRAG: Complete Research Results Extraction and Experimental Audit

**Project:** TrustRAG — A Multi-Signal Evidence Sufficiency Framework for Calibrated Abstention in Retrieval-Augmented Generation  
**Audit Date:** 2026-12-25  
**Repository:** `d:\.antigravity-ide\TrustRAG`  

---

## 1. Project Implementation Verification

All core modules of the TrustRAG pipeline were inspected and verified against the running codebase (`backend/app/`) and automated test suite (`22/22` tests passing in `tests/`):

### 1.1 PDF Ingestion & Page-Traceable Chunking
- **Implementation:** [`pdf_loader.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/ingestion/pdf_loader.py), [`text_cleaner.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/ingestion/text_cleaner.py), [`chunker.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/ingestion/chunker.py).
- **Mechanism:** `pymupdf` extracts text page-by-page (`PageContent` with 1-based `page_number`). `clean_text()` normalizes CRLF, rejoins hyphenated line wraps (`r"([A-Za-z0-9])-\s*\n\s*([A-Za-z0-9])"`), and collapses horizontal whitespace. `DocumentChunker` supports `"recursive"` (separators `("\n\n", "\n", ". ", " ", "")`) and `"fixed"` splitting with default `chunk_size=800`, `chunk_overlap=120`. Each `Chunk` receives a deterministic `chunk_id` (`{doc_slug}_p{page:03d}_c{idx:04d}`), `document_name`, `page_number`, `chunk_index`, and `char_count`.

### 1.2 Dense, Sparse, Hybrid Retrieval & Cross-Encoder Reranking
- **Embeddings ([`embedder.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/embeddings/embedder.py)):** `SentenceTransformer("all-MiniLM-L6-v2")` producing L2-normalized 384-dimensional `float32` vectors.
- **Dense Retrieval ([`vector_search.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/retrieval/vector_search.py)):** `faiss.IndexFlatIP` on normalized vectors (exact cosine similarity).
- **Sparse Retrieval ([`bm25_search.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/retrieval/bm25_search.py)):** `BM25Okapi` over lowercase alphanumeric regex tokens (`[a-z0-9]+`).
- **Hybrid Fusion ([`hybrid_search.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/retrieval/hybrid_search.py)):** Reciprocal Rank Fusion (RRF) with $k = 60$:
  $$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{sparse}\}} \frac{1}{60 + \text{rank}_r(d)}$$
- **Cross-Encoder Reranking ([`reranker.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/retrieval/reranker.py)):** `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")` jointly scores `(query, chunk.text)` pairs for the top `candidate_k` (`10`) fused candidates and returns `top_k` (`3`).

### 1.3 NLI Evidence Evaluation & Cross-Passage Consistency
- **NLI Scorer ([`nli_checker.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/evidence/nli_checker.py)):** `cross-encoder/nli-deberta-v3-small` with softmax over logits (`0: contradiction`, `1: entailment`, `2: neutral`, resolved dynamically from `model.config.id2label`), `max_length=512`.
- **Cross-Passage Consistency ([`consistency.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/evidence/consistency.py)):** Runs pairwise NLI across all $\binom{k}{2}$ retrieved passage pairs. Computes:
  $$\text{consistency\_score} = \max\left(0, \min\left(1, 1 - \max_{i < j} P_{\text{contra}}(c_i, c_j)\right)\right)$$
  Flags `has_contradiction = True` if $\max_{i < j} P_{\text{contra}}(c_i, c_j) \ge 0.65$.
- **Evidence Sufficiency ([`sufficiency.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/evidence/sufficiency.py)):** Strips `[Source N]` tags and leading meta-phrases, splits multi-clause answers, and evaluates NLI against full chunks, top-2 combined context, and individual premise sentences. Classifies evidence as:
  - `"contradictory"` if cross-passage conflict $\ge 0.65$ (or claim contradiction $\ge 0.85$ with `max_ent < 0.25`);
  - `"sufficient"` if `max_ent >= 0.55`;
  - `"insufficient"` otherwise.

### 1.4 Confidence Feature Extraction (All 12 Signals)
Defined in [`feature_extractor.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/confidence/feature_extractor.py) (`FEATURE_NAMES`):

| Group | Feature | Mathematical / Code Definition |
| :--- | :--- | :--- |
| Retrieval quality | `top1_score` | $s_1$ (top-1 reranker/retrieval score) |
| Retrieval quality | `topk_mean_score` | $\frac{1}{k}\sum_{i=1}^k s_i$ |
| Retrieval quality | `score_std` | $\sqrt{\frac{1}{k}\sum_{i=1}^k (s_i - \bar{s})^2}$ |
| Score distribution | `top1_top2_margin` | $s_1 - s_2$ (or $s_1$ if $k=1$) |
| Score distribution | `score_entropy` | $-\frac{1}{\ln k}\sum_{i=1}^k p_i \ln p_i$, where $p = \text{softmax}(s)$ |
| Evidence support | `max_entailment` | `evidence.support_score` |
| Evidence support | `mean_entailment` | `evidence.mean_entailment` |
| Evidence support | `support_coverage_ratio` | Fraction of claim sentences/passages entailed ($\ge 0.55$) |
| Evidence support | `mean_neutral` | Mean NLI neutral probability across passages |
| Passage consistency | `consistency_score` | $1 - \max_{i < j} P_{\text{contra}}(c_i, c_j)$ |
| Passage consistency | `max_contradiction` | `evidence.contradiction_score` |
| Generation uncertainty | `generation_uncertainty` | Heuristic $\text{clip}(0.15 + \min(0.6, 0.25 \cdot h) + 0.20 \cdot \mathbb{I}[\text{no citation}], 0, 1)$ where $h$ = hedge count (or external `token_uncertainty` if supplied) |

### 1.5 Confidence Estimation, Calibration & Adaptive Decision Engine
- **Estimators ([`confidence_model.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/confidence/confidence_model.py)):** `LogisticRegression` (with `StandardScaler`), `RandomForestClassifier` (`n_estimators=150, max_depth=6`), and `XGBClassifier` (`n_estimators=120, max_depth=4, lr=0.08`).
- **Calibration ([`calibration.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/confidence/calibration.py)):** `CalibratedClassifierCV` (`cv=3`, `"sigmoid"` Platt scaling or `"isotonic"`), evaluated via ECE ($M=10$ uniform bins) and Brier score.
- **Adaptive Decision Engine ([`decision_engine.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/confidence/decision_engine.py)):**
  - `CONFLICT`: if `evidence.status == "contradictory"` or `evidence.consistency.has_contradiction`.
  - `ANSWER`: if `confidence >= 0.65` and `evidence.status == "sufficient"` (or `confidence >= 0.65` on final attempt).
  - `RETRIEVE_AGAIN`: if `0.35 <= confidence < 0.65` and `attempt < 2` (expands `top_k` and `candidate_k`).
  - `ABSTAIN`: otherwise.
  - Note: When no trained ML pickle is attached to `TrustRAGPipeline` (as in default API startup), `_default_heuristic_confidence()` computes a bounded weighted linear combination of the signals.
- **LLM Generation ([`llm_client.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/generation/llm_client.py), [`answer_generator.py`](file:///d:/.antigravity-ide/TrustRAG/backend/app/generation/answer_generator.py)):** Local Ollama (`llama3.2`) or Hugging Face pipeline with numbered `[Source N]` context blocks and inline citation prompts.

---

## 2. Experimental Methodology & Hardware/Software Environment

- **Hardware:** Intel64 Family 6 Model 186 Stepping 3 (12 logical CPU cores), 16.85 GB RAM, CPU-only (`CUDA: False`).
- **Software:** Python `3.11.9`, Windows 10 (`10.0.26300`), PyTorch `2.16.0+cpu`, Sentence-Transformers `6.3.0`, Scikit-learn `1.9.1`, XGBoost `3.2.0`, NumPy `2.4.6`, Ollama `0.40.24` (`llama3.2:latest`).
- **Saved Artifacts:** All raw CSVs, JSON configs, and PNG plots are stored in `research_results/` (see `research_results/README.md`).

---

## 3. Dataset Descriptions and Sample Counts

1. **M4 Retrieval Set (`m4_hybrid_retrieval.py`):** 8 smart-agriculture passages, 5 labeled queries.
2. **Expanded Internal Retrieval Set (`audit_retrieval_and_nli.py`):** 20 multi-domain passages (agriculture, edge RL, RAG/NLP, calibration, blockchain), 20 labeled queries.
3. **NLI & Consistency Set (`audit_retrieval_and_nli.py`):** 30 author-constructed, manually reviewed `(premise, hypothesis)` pairs (10 supporting/entailment, 8 contradictory, 6 irrelevant/neutral, 6 partially supporting/neutral) + 12 passage pairs (6 consistent, 6 contradictory).
4. **Multi-Condition Confidence & Baseline Benchmark (`experiment_runner.py`):** $n = 800$ synthetic 12-dimensional feature vectors (`n_train = 560`, `n_test = 240`, `seed = 42` plus seeds `43–46`) representing Answerable (50%), Unanswerable (30%), and Contradictory (20%) queries.
5. **Real PDF & Stress-Test Scenarios (`audit_robustness_and_efficiency.py`):** `D:\Downloads\Paper 1.pdf` (6 pages, 57 recursive chunks) + 2 artificial perturbation sets across 7 scenarios.
6. **External Public Datasets (SQuAD 2.0, Natural Questions, HotpotQA):** **Not present** in `research/datasets/` and **not evaluated**.

---

## 4. Retrieval Results

### 4.1 Verification of Recorded M4 Results (5 queries, K=3)
Re-running the M4 5-query benchmark reproduced the exact previously recorded values:
- **FAISS Dense:** `Recall@3 = 0.8000`, `MRR = 0.5667`, `nDCG@3 = 0.6262` (previously reported `0.80`, `0.57`, `0.63`).
- **BM25:** `Recall@3 = 0.8000`, `MRR = 0.7000`, `nDCG@3 = 0.7262`.
- **Hybrid (RRF):** `Recall@3 = 0.8000`, `MRR = 0.6667`, `nDCG@3 = 0.7000`.
- **Hybrid + Rerank:** `Recall@3 = 1.0000`, `MRR = 0.9000`, `nDCG@3 = 0.9262` (previously reported `1.00`, `0.90`, `0.93`).

### 4.2 Expanded 20-Query Internal Evaluation (`research_results/retrieval/expanded_20q_summary.csv`)

| Method | MRR | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Precision@1 | Precision@3 | nDCG@3 | nDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 | 0.8906 | 0.8500 | 0.9000 | 0.9500 | 1.0000 | 0.8500 | 0.3000 | 0.8815 | 0.9159 |
| FAISS Dense | 0.9042 | 0.8500 | 0.9500 | 1.0000 | 1.0000 | 0.8500 | 0.3167 | 0.9065 | 0.9281 |
| Hybrid (RRF) | 0.9042 | 0.8500 | 0.9500 | 1.0000 | 1.0000 | 0.8500 | 0.3167 | 0.9065 | 0.9281 |
| **Hybrid + Rerank** | **0.9750** | **0.9500** | **1.0000** | **1.0000** | **1.0000** | **0.9500** | **0.3333** | **0.9815** | **0.9815** |

---

## 5. NLI and Evidence Results

Evaluated `cross-encoder/nli-deberta-v3-small` on 30 manually reviewed examples (`research_results/nli_evidence/nli_summary.json`):

- **Overall Accuracy:** `0.8000` (24/30) | **Macro F1:** `0.8038` | **Weighted F1:** `0.8045`
- **Per-Class Metrics:**
  - `entailment` ($n=10$): Precision = `1.0000`, Recall = `0.9000`, F1 = `0.9474`
  - `contradiction` ($n=8$): Precision = `0.5714`, Recall = `1.0000`, F1 = `0.7273`
  - `neutral` ($n=12$): Precision = `1.0000`, Recall = `0.5833`, F1 = `0.7368`
- **Confusion Matrix (rows = actual `[entailment, contradiction, neutral]`, cols = predicted):**
  - `[[9, 1, 0], [0, 8, 0], [0, 5, 7]]`
- **Contradiction Binary Detection:** Precision = `0.5714`, Recall = `1.0000`, F1 = `0.7273`, **FPR = `0.2727`**, **FNR = `0.0000`**.
- **Cross-Passage Consistency (`ConsistencyAnalyzer`, 12 pairs):** `0.7500` pair accuracy (9/12).
- **Key Finding:** `nli-deberta-v3-small` has **100% contradiction recall** (0 false negatives) but **over-predicts `contradiction` on 5/12 `neutral` (irrelevant/partial) examples**, explaining why an elevated contradiction threshold (`0.65`) is necessary in production.

---

## 6. Confidence Calibration Results

- **Prediction Target & Distinction:** Ground-truth $y \in \{0, 1\}$ represents **answerability** ($1$ = sufficient non-conflicting evidence exists to answer; $0$ = unanswerable or contradictory). It does **not** directly guarantee factual correctness of unconstrained LLM prose.
- **Calibration Setup:** `XGBoost` + `CalibratedClassifierCV(method="sigmoid", cv=3)` trained on `n_train = 560` and evaluated on `n_test = 240` (`seed=42`, `research_results/confidence_calibration/calibration_comparison.csv`):

| Confidence Method | ECE (↓) | Brier (↓) | AUROC | Precision | Recall | F1 | Answerable Conf ($\mu \pm \sigma$) | Unanswerable Conf ($\mu \pm \sigma$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Retrieval-Score Threshold | 0.0723 | 0.1495 | 0.8627 | 0.7609 | 0.8607 | 0.8077 | $0.7611 \pm 0.1996$ | $0.3421 \pm 0.2947$ |
| LLM Self-Confidence | 0.1900 | 0.1480 | 0.9413 | 0.7305 | 1.0000 | 0.8443 | $0.8391 \pm 0.0818$ | $0.4798 \pm 0.1927$ |
| Self-Consistency | 0.2543 | 0.1245 | 0.9936 | 0.7485 | 1.0000 | 0.8561 | $0.8202 \pm 0.0918$ | $0.4350 \pm 0.1476$ |
| NLI-Only | 0.1475 | 0.0546 | 0.9974 | 0.9750 | 0.9590 | 0.9669 | $0.7843 \pm 0.1267$ | $0.1513 \pm 0.1530$ |
| **TrustRAG (XGB + Sigmoid)** | **0.0138** | **0.0004** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **$0.9867 \pm 0.0073$** | **$0.0143 \pm 0.0202$** |

---

## 7. Adaptive Abstention Results

- **AURC Implementation Verification:** Verified `aurc()` in `risk_coverage.py` uses `np.trapezoid(risks, coverages)` over confidence-sorted cumulative coverages $c_i = i/n$ and selective risks $r_i = 1 - \frac{1}{i}\sum_{j=1}^i \text{correct}_j$.
- **Decision Confusion Matrix (Attempt 1, $n_{\text{test}} = 240$, `answer_threshold=0.65`, `retrieve_threshold=0.35`):**

| True Category \ Predicted Decision | `answer` | `retrieve_again` | `abstain` | `conflict` |
| :--- | :---: | :---: | :---: | :---: |
| **Answerable** ($n=122$) | 117 | 5 | 0 | 0 |
| **Unanswerable** ($n=73$) | 0 | 0 | 73 | 0 |
| **Contradictory** ($n=45$) | 0 | 0 | 2 | 43 |

- **Abstention Precision:** `1.0000` | **Abstention Recall:** `1.0000` | **Abstention F1:** `1.0000` | **AURC:** `0.0000`
- **Accuracy at Fixed Coverage (50%, 70%, 80%, 90%, 100%):** `1.0000` across all levels on the synthetic test split.

---

## 8. Six-Method Baseline Comparison (`n_test = 240`, `seed = 42`)

Independent re-execution of `run_m9_experiments()` and raw-prediction verification (`research_results/baseline_comparison/baseline_raw_predictions.csv`) **exactly reproduced** all previously recorded M9 figures:

| Method | Accuracy | Abstention Prec | Abstention Rec | Abstention F1 | AURC (↓) | ECE (↓) | Brier (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Conventional RAG | 0.5083 | 0.0000 | 0.0000 | 0.0000 | 0.5043 | 0.4917 | 0.4917 |
| Retrieval-Score Threshold | 0.7917 | 0.8333 | 0.7203 | 0.7727 | 0.1933 | 0.0723 | 0.1495 |
| LLM Self-Confidence | 0.8125 | 1.0000 | 0.6186 | 0.7644 | 0.1477 | 0.1900 | 0.1480 |
| Self-Consistency | 0.8292 | 1.0000 | 0.6525 | 0.7897 | 0.0931 | 0.2543 | 0.1245 |
| NLI-Only | 0.9667 | 0.9583 | 0.9746 | 0.9664 | 0.0227 | 0.1475 | 0.0546 |
| **TrustRAG (Proposed)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **0.0138** | **0.0004** |

### Methodological Audit Findings
- **Same test cases & no test leakage:** Confirmed all 6 methods are evaluated on the identical 240 held-out test vectors (`X[560:]`); `TrustRAG` fits only on `X[:560]`.
- **Important fairness caveat:** `TrustRAG (Proposed)` is a supervised XGBoost + sigmoid model trained on the synthetic 3-mode Gaussian distribution `X_train`, whereas the 5 baselines are fixed, untuned heuristic formulas on `X_test` without Platt calibration. Because the synthetic modes are well-separated in 12D space, `TrustRAG` achieves near-ceiling `1.0000` accuracy.

---

## 9. Ablation Study

### 9.1 Existing `experiment_runner.py` Ablations (Reproduced Exactly)
- `Full TrustRAG (12 signals)`: Accuracy = `1.0000`, AURC = `0.0000`, ECE = `0.0138`, Brier = `0.0004`.
- `w/o Passage Consistency` (drops `consistency_score` + `max_contradiction`): Accuracy = `0.9750`, AURC = `0.0207`, Brier = `0.0258` (exact match).
- `w/o NLI Support` (drops 4 NLI support signals): Accuracy = `0.9917`, AURC = `0.0056` (exact match).

### 9.2 Five-Configuration Isolated Ablation (`research_results/ablation/ablation_5config.csv`)

| Configuration | Accuracy | Abstention F1 | AURC | ECE | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full TrustRAG (12 signals) | 1.0000 | 1.0000 | 0.0000 | 0.0138 | 0.0004 |
| w/o NLI Support | 0.9917 | 0.9915 | 0.0056 | 0.0217 | 0.0050 |
| w/o Passage Consistency (only `consistency_score` dropped) | 1.0000 | 1.0000 | 0.0000 | 0.0143 | 0.0008 |
| w/o Retrieval Features | 1.0000 | 1.0000 | 0.0000 | 0.0154 | 0.0007 |
| w/o Contradiction Analysis (only `max_contradiction` dropped) | 1.0000 | 1.0000 | 0.0000 | 0.0138 | 0.0004 |

**Interpretation:** Dropping `consistency_score` and `max_contradiction` *individually* leaves the other correlated signal intact, whereas dropping *both* together (`experiment_runner.py` `w/o Passage Consistency`) degrades Accuracy to `0.9750` and Brier to `0.0258`. Dropping `NLI Support` degrades Accuracy to `0.9917`.

---

## 10. Robustness and Generalization Results

Live end-to-end evaluation of `TrustRAGPipeline` (with `Ollama llama3.2`, `NLIChecker`, `CrossEncoderReranker`, and heuristic confidence) across 7 scenarios (`research_results/robustness/robustness_7_scenarios.csv`):

| Scenario | Origin | Expected | Actual Decision | Confidence | Support | Contra | Consistency | Latency (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Missing evidence | Real PDF | `abstain` | **`abstain`** | 0.1996 | 0.0137 | 0.1301 | 0.8699 | 233.585 |
| 2. Irrelevant passages | Real PDF | `abstain` | **`abstain`** | 0.2505 | 0.0023 | 0.0282 | 0.9718 | 162.374 |
| 3. Contradictory evidence | Artificial | `conflict` | **`conflict`** | 0.4278 | 0.9815 | 0.9979 | 0.0021 | 9.462 |
| 4. Misleading evidence | Artificial | `abstain` | `answer` *(refusal text)* | 0.8771 | 0.9915 | 0.0080 | 0.9920 | 12.054 |
| 5. Partial evidence | Real PDF | `abstain` / `retrieve` | `conflict` *(false positive)* | 0.0000 | 0.0006 | 0.9047 | 0.7169 | 50.004 |
| 6. Noisy/fragmented PDF | Real PDF | `answer` | **`answer`** | 0.9312 | 0.9495 | 0.0117 | 0.9883 | 54.110 |
| 7. Multi-hop question | Real PDF | `answer` | `abstain` | 0.3393 | 0.0097 | 0.0388 | 0.9612 | 25.777 |

---

## 11. Computational Performance (`research_results/efficiency/efficiency_summary.json`)

Measured over 3 queries on `Paper 1.pdf` (57 chunks, 12-core CPU, 16.85 GB RAM, `CUDA: False`):
- **Average Retrieval Latency (Hybrid + Rerank):** `0.9073 s`
- **Average LLM Generation Latency (`llama3.2`):** `12.3219 s`
- **Average NLI + Consistency Latency (`nli-deberta-v3-small`):** `27.3585 s`
- **Average Confidence + Decision Latency:** `0.000695 s` (`0.70 ms`)
- **Conventional RAG Total Latency:** `13.2292 s`
- **TrustRAG Total Latency:** `40.5884 s` (**3.07×** Conventional RAG on CPU, dominated by sentence-level NLI batching)
- **Process RSS Memory (all 3 Hugging Face models loaded):** `1522.91 MB`
- **Average Retrieval Attempts:** `1.00` on the 3 benchmark queries (`1.00` across all 7 robustness scenarios).

---

## 12. Statistical Analysis (5 Seeds: 42, 43, 44, 45, 46)

Across 5 random seeds ($n_{\text{test}} = 240$ per seed, $N = 1200$ total paired predictions; `research_results/statistical_analysis/multi_seed_summary.csv`):

| Method | Accuracy (Mean ± SD) | 95% CI | Abstention F1 (Mean ± SD) | AURC (Mean ± SD) | ECE (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Conventional RAG | $0.5025 \pm 0.0222$ | $\pm 0.0194$ | $0.0000 \pm 0.0000$ | $0.4983 \pm 0.0257$ | $0.4975 \pm 0.0222$ |
| Retrieval-Score Threshold | $0.7833 \pm 0.0121$ | $\pm 0.0106$ | $0.7509 \pm 0.0189$ | $0.1948 \pm 0.0062$ | $0.0937 \pm 0.0228$ |
| LLM Self-Confidence | $0.7700 \pm 0.0275$ | $\pm 0.0241$ | $0.6977 \pm 0.0468$ | $0.1735 \pm 0.0223$ | $0.1997 \pm 0.0173$ |
| Self-Consistency | $0.8275 \pm 0.0120$ | $\pm 0.0105$ | $0.7901 \pm 0.0148$ | $0.0954 \pm 0.0105$ | $0.2548 \pm 0.0101$ |
| NLI-Only | $0.9675 \pm 0.0080$ | $\pm 0.0070$ | $0.9676 \pm 0.0075$ | $0.0225 \pm 0.0062$ | $0.1620 \pm 0.0155$ |
| **TrustRAG (Proposed)** | **$0.9983 \pm 0.0023$** | **$\pm 0.0020$** | **$0.9983 \pm 0.0023$** | **$0.0012 \pm 0.0016$** | **$0.0166 \pm 0.0028$** |

- **Paired $t$-tests ($N = 1200$):**
  - `TrustRAG` vs. `NLI-Only`: $t = 6.1762, \; p = 8.98 \times 10^{-10}$ (statistically significant at $\alpha = 0.05$).
  - `TrustRAG` vs. `Conventional RAG`: $t = 34.2253, \; p = 1.16 \times 10^{-179}$ (statistically significant at $\alpha = 0.05$).

---

## 13. Limitations and Unresolved Issues

1. **Synthetic feature distribution in M7/M9:** The 6-baseline, calibration, and ablation results in `experiment_runner.py` use synthetic 12D Gaussian features rather than features extracted from real public QA benchmarks, creating an optimistic ceiling (`~0.9983` accuracy) for supervised XGBoost.
2. **NLI false-positive contradiction on refusals & neutral text:** `nli-deberta-v3-small` over-predicted `contradiction` on `5/12` neutral examples (`FPR = 0.2727`) and on Scenario 5 (`partial_evidence`), where an LLM refusal (*"The provided context does not mention..."*) triggered `CONFLICT` (`0.9047`) instead of `ABSTAIN`.
3. **Entailed-refusal vs. abstention ambiguity:** In Scenario 4 (`misleading_evidence`), the LLM's own refusal was entailed by the evidence (`0.9915`), causing `DecisionEngine` to emit `ANSWER` (with refusal text) instead of `ABSTAIN`.
4. **Multi-hop NLI drop:** In Scenario 7, synthesizing claims across non-adjacent chunks lowered NLI support (`0.0097`), triggering `ABSTAIN` at `confidence = 0.3393`.
5. **CPU NLI latency:** Sentence-level NLI verification adds `27.36 s` average overhead on CPU.
6. **Heuristic fallback in live API:** `TrustRAGPipeline` defaults to `_default_heuristic_confidence()` unless a trained `ConfidenceEstimator` pickle is explicitly loaded.

---

## 14. Missing Experiments Required Before Publication

1. **Public QA Benchmark Evaluation:** Run the full pipeline on **SQuAD 2.0**, **Natural Questions**, and **HotpotQA** (e.g., 500–1,000 queries each) and train/calibrate `ConfidenceEstimator` on **real extracted 12D features** from those datasets.
2. **Factual Correctness & Citation Accuracy Audit:** Measure Exact Match / token F1 / LLM-as-judge correctness and citation precision/recall against gold spans on answered queries.
3. **Trained-Model Integration:** Train and serialize a `CalibratedConfidenceModel` on real QA features and load it in `TrustRAGPipeline` for live end-to-end evaluation.
4. **GPU Latency & Batching Benchmark:** Measure NLI and LLM latency on GPU to quantify production throughput.

---

## 15. Summary of Experimentally Supported Research Contributions

1. **Working Full-Stack Adaptive RAG Architecture:** Implemented and verified end-to-end (`PyMuPDF` ingestion, `FAISS + BM25 + RRF + CrossEncoder` retrieval, `DeBERTa-v3` NLI & consistency, 12-signal feature extraction, calibrated ML confidence, 4-way `DecisionEngine`, FastAPI + React UI).
2. **Hybrid Retrieval + Reranking Gain:** Verified on both M4 (5 queries: `MRR 0.5667 → 0.9000`) and expanded 20-query evaluation (`MRR 0.9042 → 0.9750`, `Recall@1 0.85 → 0.95`, `nDCG@3 0.9065 → 0.9815`).
3. **Real-World NLI Behavior & Thresholding Insight:** Empirically measured `nli-deberta-v3-small` (`80.0%` 3-class accuracy, `100%` contradiction recall, `27.3%` FPR on neutral pairs) and demonstrated why sentence-level premise splitting + elevated contradiction thresholds (`0.65`) are required on real PDFs.
4. **Multi-Signal Confidence & Calibration Pipeline:** Demonstrated statistically significant improvements in selective accuracy, AURC, ECE, and Brier score across 5 random seeds on the multi-condition feature benchmark, while identifying the exact dataset-realism gaps needed for final journal/conference submission.

---

## Final Audit Classification

### VERIFIED RESULTS
*(Supported by actual implementation and experimental evidence executed in this audit)*
- **Unit & Integration Tests:** `22/22` tests passing (`tests/`).
- **M4 5-Query Retrieval Verification:** `FAISS Dense` (`Recall@3=0.8000, MRR=0.5667, nDCG@3=0.6262`) vs. `Hybrid + Rerank` (`Recall@3=1.0000, MRR=0.9000, nDCG@3=0.9262`).
- **Expanded 20-Query Internal Retrieval:** `Hybrid + Rerank` (`Recall@1=0.9500, Recall@3=1.0000, MRR=0.9750, nDCG@3=0.9815`).
- **30-Example NLI & 12-Pair Consistency Evaluation:** NLI accuracy `0.8000`, Macro F1 `0.8038`, Contradiction Recall `1.0000` / FPR `0.2727`; Consistency pair accuracy `0.7500`.
- **M9 6-Method Baseline, 5-Config Ablation & 5-Seed Statistical Tests (Synthetic 12D Benchmark):** Reproduced `m9_benchmark_results.json` exactly (`TrustRAG` 5-seed Accuracy `0.9983 ± 0.0023`, AURC `0.0012 ± 0.0016`, ECE `0.0166 ± 0.0028`; paired $t$-test vs. `NLI-Only` $p = 8.98 \times 10^{-10}$).
- **7-Scenario Robustness & Live Ollama Latency Audit:** Verified on `Paper 1.pdf` + `llama3.2` (`avg_conventional_total_s = 13.23 s`, `avg_trustrag_total_s = 40.59 s`, `process_rss_mb = 1522.91 MB`).

### PROVISIONAL RESULTS
*(Previously reported or partially constrained by synthetic/small-scale data)*
- **M7 Calibration Benchmark (`m7_confidence_calibration.py`):** `1.0000` AUC/Accuracy on `n_test=180` synthetic Gaussian vectors (verified computationally, but provisional scientifically because features are synthetic rather than extracted from real QA datasets).

### MISSING RESULTS
*(Experiments that must still be conducted before IEEE/Springer submission)*
- **Public Dataset Benchmarks:** End-to-end evaluation on **SQuAD 2.0**, **Natural Questions**, and **HotpotQA**.
- **Real-Feature Trained Confidence Model:** Training and calibrating `LogisticRegression` / `RandomForest` / `XGBoost` on features extracted from real QA corpora rather than synthetic distributions.
- **Answer Factual Correctness & Citation Accuracy:** Gold-span EM/F1 and citation precision/recall on answered queries.
- **GPU Performance Benchmark:** Latency & throughput comparison on CUDA hardware.
