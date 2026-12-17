# Retail Credit Risk Scorecard Project

An end-to-end Siddiqi-compliant (*Intelligent Credit Scoring*) retail credit scoring pipeline comparing a **Combined Scorecard (`M3_Bal`, `16` features)** against a **Separated 3-Source Modular Scorecard (`15` features)** across **95,225 policy-eligible customers**.

## Quick Links
- **[Executive Project Summary & Reader's Guide](PROJECT_SUMMARY.md)** — Full walkthrough of methodology (`NB 1–7`), findings, risk grades, and deployment strategy.
- **[2025 Independent Model Validation Summary](VALIDATION_SUMMARY_2025.md)** — 2nd-line post-deployment monitoring pack on `30,000` unseen 2025 originations (`8 Green, 3 Amber, 0 Red` — Conditionally Approved).
- **[Data Dictionary](DATA_DICTIONARY_SIMPLE.md)** — Column definitions for `customer_info.csv`, `cic_bureau.csv`, and `transaction_history.csv`.
- **[Production Scoring CLI](scripts/predict.py)** — Decoupled raw-to-score inference engine (`0` point drift vs. development).
- **[Interactive Excel Scorecard](data/scorecard/Credit_Scorecard_Interactive.xlsx)** — Dropdown-driven calculator supporting `Combined M3_Bal` and `Separated Modular` (`Full`, `Thin-File / No CIC`, `New-to-Bank / No Txn`) scoring.

## Project Structure
- `scripts/` — Sequential notebooks (`1` Cleaning & EDA → `2` Feature Engineering → `3` Optimal WoE Binning → `4.1` Separated Model & `4.2` Combined Model → `5` Scorecard Conversion → `6` Inference & Scoring → `7` Independent Validation) plus `predict.py`.
- `data/cleaned/`, `data/features/`, `data/woe/` — Cleaned splits, engineered features, exact DP bin rules (`woe_bin_rules.json`), Train-fitted WoE matrices, and champion specs.
- `data/scorecard/` — Exported integer points CSVs, `scorecard_runtime_config.json`, and `Credit_Scorecard_Interactive.xlsx`.
- `data/future_2025/` — Unseen 2025 validation batch (`30,000` customers), `scored_2025.csv`, `scored_2025_bins.csv`, and realized `outcomes_2025.csv`.
- `docs/images/` — Exported development and 2025 validation monitoring charts.
