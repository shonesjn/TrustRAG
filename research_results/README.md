# TrustRAG Reproducibility Package

This directory contains all raw predictions, calculated metrics, experiment configurations, and high-resolution figures generated during the TrustRAG experimental audit.

## Directory Structure

- `system_verification/` — Active system configuration (`system_config.json`).
- `retrieval/` — M4 5-query verification (`m4_5q_verification.json`) and expanded 20-query evaluation (`expanded_20q_summary.csv`, `expanded_20q_predictions.csv`).
- `nli_evidence/` — 30-example NLI evaluation (`nli_30_predictions.csv`, `nli_summary.json`) and 12-pair consistency evaluation (`consistency_12pairs.csv`).
- `confidence_calibration/` — 5-method calibration comparison (`calibration_comparison.csv`).
- `abstention/` — Adaptive decision confusion matrix and fixed-coverage accuracy (`abstention_summary.json`).
- `baseline_comparison/` — 6-method baseline raw predictions (`baseline_raw_predictions.csv`) and summary (`baseline_summary.csv`).
- `ablation/` — 5-configuration ablation study (`ablation_5config.csv`).
- `robustness/` — 7-scenario end-to-end stress test (`robustness_7_scenarios.csv`).
- `efficiency/` — Latency and memory measurements (`latency_benchmark.csv`, `efficiency_summary.json`).
- `statistical_analysis/` — 5-seed mean/std/95% CI (`multi_seed_summary.csv`) and paired t-tests (`paired_significance_tests.json`).
- `figures/` — High-resolution PNG plots (retrieval, NLI confusion matrix, reliability diagrams, confidence distribution, decision confusion matrix, risk-coverage, baselines, ablation).
- `experiment_configurations/` — Complete hyperparameter, seed, and hardware/software snapshot (`all_experiments_config.json`).

## How to Reproduce

Run from the repository root (`TrustRAG/`):

```powershell
# 1. Automated unit & integration tests (22 tests)
.\.venv\Scripts\pytest.exe tests\ -v

# 2. Part B (Retrieval) & Part C (NLI / Consistency)
.\.venv\Scripts\python.exe research\experiments\audit_retrieval_and_nli.py

# 3. Parts D, E, F, G, J (Calibration, Abstention, Baselines, Ablation, Multi-seed Stats)
.\.venv\Scripts\python.exe research\experiments\audit_calibration_abstention_stats.py

# 4. Parts H & I (7 Robustness Scenarios & Live Ollama Latency/Memory) - requires `ollama serve`
.\.venv\Scripts\python.exe research\experiments\audit_robustness_and_efficiency.py
```
