# TrustRAG Real-World Validation Package

## Files
- `raw_predictions.csv` — Question-level outputs for all 80 questions (20 SQuAD 2.0 answerable, 20 SQuAD 2.0 unanswerable, 20 HotpotQA multi-hop, 20 controlled contradictions) with live `llama3.2`, hybrid retrieval + reranking, and DeBERTa NLI.
- `extracted_features_12d.csv` — Real 12-dimensional feature vectors extracted for each of the 80 questions.
- `checkpoint_results.jsonl` — Per-question JSONL checkpoint log.
- `models_calibration_3seeds.csv` — Logistic Regression, Random Forest, and XGBoost (Uncalibrated, Sigmoid, Isotonic) across seeds `42, 43, 44`.
- `baselines_real_3seeds.csv` & `baselines_real_agg.csv` — 6-method baseline comparison on real extracted features (3-seed mean ± std).
- `ablation_real_3seeds.csv` & `ablation_real_agg.csv` — 5-configuration ablation study on real extracted features (3-seed mean ± std).
- `robustness_before_after.csv` — Before/after comparison of the 7 robustness scenarios following the 3 targeted fixes.
- `validation_metadata.json` — Dataset counts, split sizes, and summary metrics.
- `models/` — Saved real-trained models (`trustrag_real_rf.pkl`, `trustrag_real_logreg.pkl`).
- `figures/` — `real_world_risk_coverage.png`, `real_world_baselines.png`, `real_world_reliability.png`.

## Reproducibility
```powershell
.\.venv\Scripts\python.exe research\experiments\real_world_validation.py
```
(Requires `ollama serve` with `llama3.2:latest`.)
