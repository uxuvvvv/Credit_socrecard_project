# Retail Credit Risk Scorecard Project — Reader's Guide & Summary

Welcome to the **Retail Credit Risk Scorecard Project**. This guide explains the **business problem, data sources, step-by-step methodology, key findings, governance limitations, and deliverables** in plain English for someone new to retail credit scoring.

---

## Executive Summary (TL;DR)

- **Scope & Data:** Built on **95,225 policy-eligible retail customers** (`2024` snapshots, with **Q4 `Oct–Dec 2024`, `23,727` rows** held out as OOT), then deployed via [`scripts/predict.py`](scripts/predict.py) and independently validated on **30,000 unseen 2025 originations**.
- **Champion Model:** **`Model 2: Combined M3_Bal`** (`16` features across `13/14` business pillars, `Max VIF = 2.73`) achieves **`40.62%` 2024 OOT Gini** (`30.00%` integer KS), **`41.24%` 2025 validation Gini** (`0.0084` PSI), healthy **Calibration Slope (`0.962` in 2024 OOT / `0.974` in 2025)**—beating **`Model 1: Separated Modular`** by **`+1.50 pp`** (2024 OOT) while matching 28–32 feature Lasso/Ridge/GBM benchmarks.
- **Validation & Production Status:** **`CONDITIONALLY APPROVED — FIT FOR USE` (`8 Green`, `3 Amber`, `0 Red`)** on 2025 out-of-time monitoring (see [VALIDATION_SUMMARY_2025.md](VALIDATION_SUMMARY_2025.md)). Deploy **`Model 2 (M3_Bal)`** for general underwriting via [`scripts/predict.py`](scripts/predict.py) and [Credit_Scorecard_Interactive.xlsx](data/scorecard/Credit_Scorecard_Interactive.xlsx); monitor `2026 Q1 E/O` for an intercept-only PD recalibration review.

---

## 1. Project Overview, Data Sources & Time Discipline

### What Problem Are We Solving?
When a lender evaluates a borrower, it estimates **Default Risk**: the probability of reaching **90+ days past due (`90+ DPD`)** within the next **12 months** (`default_12m = 1`).

Rather than deploying an opaque black-box ML model, retail banking uses **Points-Based Credit Scorecards** (following Naeem Siddiqi's *Intelligent Credit Scoring*):
- Each attribute (e.g., age, cash balance, card utilization) is grouped into risk-ordered ranges ("bins") with **integer points**.
- Summing those points yields a transparent **Credit Score** (**higher score = safer borrower**) that maps directly to an **Implied Probability of Default (PD)**.

### The Three Data Sources & Data Dictionary
Full column-level definitions are documented in the **[Data Dictionary](DATA_DICTIONARY_SIMPLE.md)**.

| Data Source & Raw File | Key Date Column | Cleaned Scope | What It Captures |
| :--- | :--- | :--- | :--- |
| **Customer Information** ([`data/customer_info.csv`](DATA_DICTIONARY_SIMPLE.md#1-datacustomer_infocsv)) | `snapshot_date` | `95,225` eligible customers | Observation cut-off date, demographics, declared income, employment, housing, loan product, **and the dependent variable (`default_12m`) + outcome (`max_dpd_12m`)** *(saved to `data/cleaned/customer_info_cleaned.csv`)* |
| **CIC Credit Bureau** ([`data/cic_bureau.csv`](DATA_DICTIONARY_SIMPLE.md#2-datacic_bureaucsv)) | `cic_report_date` | `91,094` cleaned rows (`89,494` matched to eligible customers) | External bureau score, debt group (`1–5`), card limits & utilization, inquiries, and past delinquencies across all credit institutions |
| **Transaction History** ([`data/transaction_history.csv`](DATA_DICTIONARY_SIMPLE.md#3-datatransaction_historycsv)) | `txn_date` | `2,692,649` cleaned rows (`2,660,445` matched across `91,502` eligible customers) | 6-month internal cash inflows/outflows, balances, salary credits, ATM advances, and bounced debits (`FAILED_NSF`) |

### Why Controlling Dates Is Critical in Credit Scoring
Time discipline separates a valid underwriting scorecard from an artificially inflated one:

| Date Control | What It Prevents / Ensures | How This Project Enforces It |
| :--- | :--- | :--- |
| **1. Point-in-Time Cut-Off (`<= snapshot_date`)** | Prevents **look-ahead leakage**—at scoring time, a model cannot see bureau reports or transactions occurring *after* `snapshot_date`. | Post-snapshot CIC reports are removed *before* deduplicating to the latest pull (`0` post-snapshot rows), and transactions are restricted to the 6 months ending at `snapshot_date`. |
| **2. Observation vs. Outcome Separation** | Ensures predictors (`<= snapshot_date`) never overlap with the future default window. | `default_12m` (`90+ DPD`) and `max_dpd_12m` are observed strictly over the **12 months *after* `snapshot_date`**. |
| **3. Temporal Out-of-Time (`OOT`) Split** | Tests whether the scorecard survives **future cohorts** and macro/mix shifts rather than only same-period random splits. | `Jan–Sep 2024` forms Train (`80%`) and OOS (`20%`); **Q4 (`Oct–Dec 2024`)** is held out untouched as OOT. |

### Two Competing Scorecard Architectures
- **Model 1 — Separated 3-Source Modular Scorecards:** Builds three independent sub-scorecards (Customer, CIC, Transaction) and combines them with a weighted roll-up formula, supporting independent updates and missing-source fallbacks (**Thin-File / No CIC** and **New-to-Bank / No Txn**).
- **Model 2 — Combined Scorecard (`M3_Bal`):** Pools all three sources into one unified scorecard so cross-source relationships are weighed jointly under strict multicollinearity limits.

---

## 2. Quick Glossary for First-Time Readers

| Term | Plain-English Meaning |
| :--- | :--- |
| **Default (`90+ DPD`)** | Borrower reaches 90+ days past due within 12 months after `snapshot_date` (`default_12m = 1`). |
| **WoE (Weight of Evidence)** | Numeric value per bin measuring how strongly it separates Good from Bad borrowers (`> 0` safer, `< 0` riskier). |
| **IV (Information Value)** | Overall univariate predictive strength (`< 0.02` useless, `0.02–0.10` weak, `0.10–0.30` medium, `> 0.30` strong). |
| **Train / OOS / OOT** | **Train** (`Jan–Sep`, 80%) fits models; **OOS** (*Out-of-Sample*, `Jan–Sep`, 20%) tests unseen same-period customers; **OOT** (*Out-of-Time*, `Oct–Dec` Q4) tests future months. |
| **Gini & KS** | Rank-ordering metrics (`0%` = random, `100%` = perfect). **Gini** measures overall ranking; **KS** measures peak separation between Good and Bad score distributions. |
| **VIF (Variance Inflation Factor)** | Measures overlap (multicollinearity) among features. Keeping `VIF <= 3.0` prevents unstable weights. |
| **Exact-MLE** | Standard unpenalized Maximum Likelihood Logistic Regression (`C = inf`), ensuring clean statistical $p$-values and weights. |
| **Out-of-Fold (OOF) Predictions** | Cross-validated predictions generated on Train chunks held out from fitting, preventing overfitting when estimating blend weights. |
| **Ablation** | Simulating a missing data source across the whole portfolio by zeroing it out to measure its incremental predictive lift. |
| **PDO (Points to Double Odds)** | Scaling rule: **`600 @ 50:1` Good:Bad odds (`1.96%` PD)** with **`PDO = 20`** (+20 points doubles Good:Bad odds). |
| **Brier Score, Slope & HL Test** | Probability accuracy (**Brier**: lower is better), risk-spacing alignment (**Calibration Slope**: `1.00` = ideal), and Hosmer-Lemeshow test (`p > 0.05` = predicted PDs match actuals). |
| **PSI, CSI & Points Shift** | **PSI** tracks overall score drift and **CSI** tracks feature drift (`< 0.10` = Green); **Characteristic Points Shift** measures average point change per feature (`OOT - Train`). |

---

## 3. End-to-End Methodology

```mermaid
flowchart LR
    A["3 Raw CSVs\n(97,500 Raw)"] --> B["NB 1: Cleaning & Split\n95,225 Eligible\nTrain / OOS / OOT"]
    B --> C["NB 2: Feature Eng.\n90 -> 39 Combined\n(40 Unique)"]
    C --> D["NB 3: WoE Binning\n37 Exported Features\n(0 unintended inversions)"]
    D --> E1["NB 4.1: Model 1\nSeparated (15 Feats)\n39.12% OOT Gini"]
    D --> E2["NB 4.2: Model 2\nCombined M3_Bal (16 Feats)\n40.62% OOT Gini"]
    E1 --> F["NB 5: Siddiqi Scorecard\nCSVs + Runtime Config\n+ Interactive Excel"]
    E2 --> F
    F --> G["NB 6 & predict.py\nDecoupled Batch Scoring\n(30,000 Unseen 2025)"]
    G --> H["NB 7: 2nd-Line Validation\n8 Green, 3 Amber, 0 Red\nConditionally Approved"]
```

### Stage 1 — Data Cleaning, Population Definition & Temporal Holdout
- **Notebook:** [1. Cleaning_Data_and_EDA.ipynb](scripts/1.%20Cleaning_Data_and_EDA.ipynb)
- **Purpose:** Clean the three raw CSVs, define the policy-eligible lending population, inspect baseline risk trends (EDA), and lock the `train` / `oos` / `oot` split upfront.
- **General Workflow:**
  1. Audit row counts and `customer_id` coverage across the three raw CSVs.
  2. Drop post-snapshot CIC records (`cic_report_date > snapshot_date`) before deduplicating to the latest valid report per customer.
  3. Fix numerical anomalies (unit-entry income errors, negative/impossible job tenures) and standardize categorical labels.
  4. Exclude active Non-Performing Loans (NPLs), lock the holdout split, run EDA, and export `data/cleaned/*.csv`.
- **Dependent Variable vs. Exclusion Source:** The **dependent variable (`default_12m`, plus `max_dpd_12m`) is stored in [`data/customer_info.csv`](DATA_DICTIONARY_SIMPLE.md#1-datacustomer_infocsv)** (`data/cleaned/customer_info_cleaned.csv` after cleaning) and measures future default after `snapshot_date`. By contrast, the **2,275 excluded Active NPLs** come from **`cic_debt_group_current >= 3` in [`data/cic_bureau.csv`](DATA_DICTIONARY_SIMPLE.md#2-datacic_bureaucsv)** (current bureau status *at* `snapshot_date`, **not** the dependent variable).

| Population Breakdown (`97,500` Raw → `95,225` Eligible) | Source & Field Used | Customers | Rate / Share | Treatment |
| :--- | :--- | :---: | :---: | :--- |
| **Excluded: Active NPLs (`cic_debt_group_current >= 3`)** | CIC Bureau (`data/cic_bureau.csv`, snapshot status) | 2,275 | 20.70% default | Excluded (already in default at snapshot) |
| **Policy-Eligible: Clean Good (`0–29 DPD`)** | Customer Info (`data/customer_info.csv`, `max_dpd_12m`) | 86,120 | 90.44% share | Retained (`default_12m = 0`) |
| **Policy-Eligible: Indeterminates (`30–89 DPD`)** | Customer Info (`data/customer_info.csv`, `max_dpd_12m`) | 3,001 | 3.15% share | Retained (`default_12m = 0`) |
| **Policy-Eligible: Bad / Default (`90+ DPD`)** | Customer Info (`data/customer_info.csv`, `default_12m`) | 6,104 | 6.41% default | Retained (`default_12m = 1`) |

| Locked Holdout Split | Snapshot Period | Customers | Defaults | Default Rate | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train (80% Jan–Sep)** | `2024-01` – `2024-09` | 57,198 | 3,503 | **6.12%** | Feature screening, WoE binning, model fitting |
| **OOS (20% Jan–Sep)** | `2024-01` – `2024-09` | 14,300 | 876 | **6.13%** | Same-period unseen generalization check |
| **OOT (Q4 Holdout)** | `2024-10` – `2024-12` | 23,727 | 1,725 | **7.27%** | Strictly untouched future validation |

<details>
<summary>Stage 1 Technical Cleaning Controls</summary>

- Preserved over-limit credit utilization (`> 1.0`) rather than converting extremes to `NaN` (over-limit borrowers default at higher rates and should not fall into a neutral `Missing` bin).
- Isolated declared `monthly_income_vnd` in Customer Information from transaction payroll imputation (`monthly_income_verified_vnd` is kept strictly for Combined modeling).
- Cleaned impossible `employment_tenure_months` values exceeding `(age - 16) * 12`.

</details>

### Stage 2 — Feature Engineering & Train-Only Screening
- **Notebook:** [2. Feature_Engineering_and_Screening.ipynb](scripts/2.%20Feature_Engineering_and_Screening.ipynb)
- **Purpose:** Turn raw customer, credit bureau, and 2.69M transaction rows into clear risk indicators, then remove weak or duplicate features using **only the training set**.
- **General Workflow:**
  1. **Engineer standalone features per table:**
     - *Customer Information (`customer_info` — 20 variables):* Added `income_per_dependent` (income per family member supported), `tenure_to_age_ratio` (job tenure relative to adult working years), and `limit_to_annual_income` (bank credit limit vs. annual declared income).
     - *Credit Bureau (`cic_bureau` — 25 variables):* Added `card_utilization` (card balance divided by card limit), `cic_over_limit_flag` (debt > limit), `inq_3m_to_12m` (recent vs. annual inquiry speed), `total_credit_accounts` (loans + cards), and `has_cic_record`.
     - *Transaction History (`transaction_history` — 39 variables):* Summarized 6 months of bank activity before `snapshot_date` into cashflows, balances, salary counts, ATM advances, high-risk spend, and bounced payments.
  2. **Engineer cross-table ratios (Combined Model only — 6 variables):** Built affordability and verification ratios across tables, including `dti_cic` (monthly bureau debt ÷ verified income), `outflow_to_income` (monthly spending ÷ verified income), and `bal_to_income_months` (average balance in months of income).
  3. **Filter by Train IV & correlation:** Dropped weak features using domain-tiered `Train IV` cutoffs (`>= 0.02 / 0.05 / 0.10`) and removed near-identical twins (`|Spearman r| >= 0.95`), saving `data/features/*.csv`.
- **Key Project-Specific Variables Explained:**
  - **Settled vs. Bounced Transactions (`SUCCESS` vs. `FAILED_NSF`):** `txn_status == "SUCCESS"` marks completed payments, while `FAILED_NSF` marks debits rejected for *Non-Sufficient Funds*. Bounced debits (`11,313` rows / `48.32B VND`) are excluded from spending totals and tracked strictly in distress features like `nsf_count` (count of NSF failures in 6 months).
  - **Account Balance & Volatility Features:** `bal_end` is the ending balance before `snapshot_date` (using `txn_id`, transaction ID, to break same-day ties); `bal_cv` measures relative swings (`std / (mean + 1)`) instead of raw VND dispersion (`bal_std`, which grows with income); `bal_to_monthly_outflow` measures cash runway (ending balance ÷ monthly settled spending); and `bal_trend_3m` compares the recent 3-month balance to the prior 3 months.
  - **Special Code on `card_utilization`:** Borrowers with a CIC file but **0 credit cards** are coded as `-1.0` (*No Credit Card*), kept separate from true `NaN` (*No CIC Record*).

| Feature Group | Train IV Cutoff | Rationale | Initial | Kept After IV | Kept After `\|r\| < 0.95` |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Customer Information** (`customer_info`) | **`>= 0.02`** | Static application fields have lower IV (`0.02–0.10`) but are vital when bureau/transaction history is missing. | 20 | 11 | **11** |
| **Credit Bureau** (`cic_bureau`) | **`>= 0.05`** | Removes noisy secondary bureau fields (`0.02–0.05`) while retaining key risk & inquiry signals. | 25 | 12 | **10** |
| **Transaction History** (`transaction_history`) | **`>= 0.10`** | 39 correlated cashflow metrics (`IV` up to `> 0.40`), so a `0.10` bar keeps only medium-to-strong signals. | 39 | 26 | **16** |
| **Cross-Table Ratios** *(Combined only)* | **`>= 0.05`** | Joined debt-to-income and spending ratios; 4 pass `IV >= 0.05` and 3 survive near-duplicate pruning. | 6 | 4 | **3** |
| **Combined Pool Total** | **Tiered (`0.02 / 0.05 / 0.10`)** | Combined candidate pool fed into Stage 3 optimal binning (`10` Customer + `10` CIC + `16` Txn + `3` Cross-Table). | **90** | **53** | **39** |

> **Table Note (`40` Unique vs. `39` Combined):** `monthly_income_vnd` (`IV = 0.0851`) survives in standalone `source1_customer_info.csv` (`11` features) because `total_credit` is absent there, whereas in `combined_features.csv` it is pruned by the `|r| >= 0.95` filter against Transaction History's `total_credit` (`|r| = 0.978`, higher `IV = 0.1358`)—leaving `39` combined features (`40` unique features across all exported tables).

### Stage 3 — Optimal WoE Binning & Monotonicity Enforcement
- **Notebook:** [3. Optimal_WoE_Binning.ipynb](scripts/3.%20Optimal_WoE_Binning.ipynb)
- **Purpose:** Convert raw numbers and categories into clean, business-logical Weight-of-Evidence (WoE) buckets ready for logistic scorecard modeling.
- **General Workflow:**
  1. Fit an unconstrained 1D Dynamic Programming (DP) optimal binning engine strictly on `train` (`>= 5%` bin share, `>= 100` bads/bin, `Chi-Square p <= 0.05` and `|ΔWoE| >= 0.10` for numeric features) and plot every feature.
  2. Diagnose non-monotonic shapes (sampling noise vs. structural peaks vs. product-mix confounding).
  3. Drop confounded features, re-fit Train-only WoE bins with explicit monotonicity constraints, apply them across `train`/`oos`/`oot`, and export [woe_bin_rules.json](data/woe/woe_bin_rules.json) and [woe_iv_summary.csv](data/woe/woe_iv_summary.csv).
- **From `40` Unique Features (Stage 2) to `37` Exported Features:**
  - Dropped **3 features exhibiting Simpson's Paradox** (product-mix confounding across `product_type`): `limit_to_annual_income`, `debt_to_annual_income`, and `inq_3m_to_12m`.
  - **Replaced `days_since_last_nsf` 1-for-1 with binary `has_nsf`** (`40 - 3 = 37` exported features, leaving missing-transaction rows safely as `NaN`); before NB 4.1/4.2 modeling, `has_nsf` is excluded as an exact duplicate of `nsf_count` (`IV = 0.2514`). Among the `37` exports, `36` are monotonic and `1` (`salary_count`, 6-month salary deposit count) is intentionally kept as a documented non-monotonic structural peak (**0 unintended inversions**).

### Stage 4A — Model 1: Separated 3-Source Modular Scorecards
- **Notebook:** [4.1 Model_1_Separated_Scorecards.ipynb](scripts/4.1%20Model_1_Separated_Scorecards.ipynb)
- **Purpose:** Build three independent source scorecards (`S1` Customer Info, `S2` CIC Bureau, `S3` Transaction History) and estimate optimal blend weights—including fallbacks when a source is missing.
- **General Workflow:**
  1. Compare `VIF <= 5.0` vs. strict `VIF < 2.0` stepwise exact-MLE logistic models within each source (`15` features total: `5 + 6 + 4`).
  2. Run **200 bootstrap resamples** on **5-fold Out-of-Fold (OOF) Train logits** (rounded to `0.05`) to derive weights for **Full 3-Source**, **Thin-File (No CIC)**, and **New-to-Bank (No Txn)** modes.
  3. Calibrate 2-source fallbacks on **actual missing-source Train cohorts**, separate simulated portfolio ablation from real missing-source OOT evaluation, verify 5-fold CV + monthly stability, and export [model1_champion_spec.json](data/woe/model1_champion_spec.json).

| Sub-Scorecard | Selected Features (`VIF < 2.0`) | Feats | Max VIF | OOT Gini | Full Wt | No-CIC Wt | No-Txn Wt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Customer Info (`S1_V2`)** | `age`, `employment_type`, `income_per_dependent`, `housing_status`, `product_type` | 5 | 1.27 | 24.50% | **15%** | **30%** | **40%** |
| **CIC Bureau (`S2_V2`)** | `cic_score`, `card_utilization`, `cic_credit_utilization_ratio`, `cic_num_inquiries_12m`, `cic_card_limit_vnd`, `cic_has_npl_history_36m` | 6 | 1.81 | 31.67% | **35%** | 0% | **60%** |
| **Transaction (`S3_V3`)** | `bal_end`, `nsf_count`, `cash_adv_count`, `high_risk_count` | 4 | 1.96 | 37.05% | **50%** | **70%** | 0% |

### Stage 4B — Model 2: Combined Scorecard (`M3_Bal`)
- **Notebook:** [4.2 Model_2_Combined_Scorecards.ipynb](scripts/4.2%20Model_2_Combined_Scorecards.ipynb)
- **Purpose:** Build a single unified scorecard across all three sources by grouping correlated features into business pillars and benchmarking against regularized ML models.
- **General Workflow:**
  1. Cluster WoE features by `|r|` into **14 business pillars** and compare 7 Gini-based exact-MLE selection strategies under varying VIF caps (`< 2.0`, `<= 3.0`, `< 5.0`).
  2. Refine Base `M3` (`VIF <= 3.0`, `12/14` pillars) strictly using **Train Gini** and **5-Fold Train CV Gini** (keeping OOT untouched) into **`M3_Bal`** (`16` features across **13/14 pillars**, `Max VIF = 2.73`, `Max p = 0.0290`, **0 sign flips** across all 5 folds).
  3. Benchmark `M3_Bal` against `Base M3`, `L1 (Lasso)`, `L2 (Ridge)`, and `HistGradientBoosting`, run conditional 5-fold CV + monthly stability checks, and export [model2_champion_spec.json](data/woe/model2_champion_spec.json).

| Source Group | `M3_Bal` Promoted Features (`16` Total, `13/14` Pillars) | Count | Top Train IV Driver |
| :--- | :--- | :---: | :--- |
| **Customer Info** | `age`, `housing_status`, `employment_tenure_months`, `income_per_dependent`, `product_type` | 5 | `age` (`0.0876`) |
| **CIC Credit Bureau** | `cic_score`, `card_utilization`, `cic_num_dpd30_last_12m`, `cic_num_inquiries_12m`, `cic_card_limit_vnd` | 5 | `cic_score` (`0.2290`) |
| **Transaction History** | `bal_to_monthly_outflow`, `nsf_count`, `bal_trend_3m`, `salary_count`, `cash_adv_count` | 5 | `bal_to_monthly_outflow` (`0.4237`) |
| **Cross-Table Merged** | `dti_cic` | 1 | `dti_cic` (`0.1290`) |

<details>
<summary>Stage 4B Technical Implementation Details (`Base M3` → `M3_Bal` Swap)</summary>

- Base `M3` (`12/14` pillars) omitted Pillar 14 (*Account Liquidity Buffer*) because `outflow_to_inflow` correlated at `r = 0.795` with balance level, pushing any balance feature above `VIF = 3.0`.
- Swapping Pillar 13's `outflow_to_inflow` for `bal_trend_3m` (3-month balance momentum) and replacing `high_risk_count` (weakest `p`-value in Base `M3`) with `bal_to_monthly_outflow` (cash runway) unlocked Pillar 14 while keeping `16` features and tightening `Max VIF = 2.73` (`Max p = 0.0290`).

</details>

### Stage 5 — Siddiqi Scorecard Conversion & Production Validation
- **Notebook:** [5. Scorecard_Conversion_and_Validation.ipynb](scripts/5.%20Scorecard_Conversion_and_Validation.ipynb)
- **Purpose:** Convert both champion models into integer points tables, audit calibration and population stability, and export scoring tools.
- **General Workflow:**
  1. Scale both champions to **`600 @ 50:1` Good:Bad odds, `PDO = 20`** as distributed all-positive integer points mapped directly via exact DP `Bin_Order` (with exact `Lower_Bound` / `Upper_Bound` cutoffs).
  2. Validate 20-pt Risk Grades (`A`–`F`), Q4 OOT Gains/Lift, tie-aware `roc_curve` KS, calibration (`Brier`, `Calibration Slope`, Hosmer-Lemeshow $\chi^2$), and stability (`10-Decile PSI`, `Feature CSI`, `Characteristic Points Shift`).
  3. Export lookup CSVs, `scorecard_runtime_config.json`, a raw-or-label Python `score_customer()` helper, and [Credit_Scorecard_Interactive.xlsx](data/scorecard/Credit_Scorecard_Interactive.xlsx).

<details>
<summary>Stage 5 Technical Scaling & Roll-Up Details</summary>

- **Siddiqi Constants:** $\text{Factor} = 20 / \ln(2) = 28.8539$, $\text{Offset} = 600 - \text{Factor}\cdot\ln(50) = 487.1229$.
- **Model 1 Modular Roll-Up:** Combines the 3 standalone integer sub-scores via $\text{Score} = \text{round}(c_0 + \gamma(w_1 S_1 + w_2 S_2 + w_3 S_3))$, where Full `15/35/50` uses `c0 = -244.61`, `gamma = 1.4322`, keeping full `S1` point resolution instead of collapsing small customer weights into 3 integers.
- **Exact `Bin_Order` Lookup:** Eliminates float-rounding dictionary collisions and matches raw applicant values deterministically to exported bounds.

</details>

### Stage 6 — Decoupled Production Inference (`predict.py`)
- **Notebook & CLI:** [6. Inference_and_Scoring.ipynb](scripts/6.%20Inference_and_Scoring.ipynb) & [`scripts/predict.py`](scripts/predict.py)
- **Purpose:** Run fast, standalone batch scoring on raw, label-free feeds using only NumPy/Pandas and the 5 frozen runtime artifacts (`woe_bin_rules.json`, scorecard CSVs, risk grades, and [scorecard_runtime_config.json](data/scorecard/scorecard_runtime_config.json)).
- **General Workflow & Results:**
  1. **Raw Q4 2024 Parity Audit:** Stripped labels from raw Q4 2024 data and verified **100% exact score parity (`23,727 / 23,727` rows, `0` max point diff)** and **`601 / 601` NPL knockouts** against development notebooks (`1.84s`).
  2. **2025 Unseen Batch Scoring:** Scored `30,000` unseen 2025 applicants (`2.62s`, `0` neutral fallbacks) into `data/future_2025/scored_2025.csv` and `scored_2025_bins.csv`, including automatic Model 1 routing (`Full`, `ThinFile`, `NTB`, `S1_Only`) and feature-level adverse-action reason codes.

### Stage 7 — 2nd-Line Independent Model Validation (`2025` Monitoring)
- **Notebook & Full Report:** [7. Independent_Model_Validation.ipynb](scripts/7.%20Independent_Model_Validation.ipynb) & **[VALIDATION_SUMMARY_2025.md](VALIDATION_SUMMARY_2025.md)**
- **Purpose:** Conduct an independent post-deployment audit of the frozen 2024 scorecards across 12 months of realized 2025 outcomes (`outcomes_2025.csv`) using a formal **Green / Amber / Red** governance scorecard.
- **Key Outcome (`8 Green`, `3 Amber`, `0 Red` — Conditionally Approved):**
  - **All Green Stability & Discrimination:** Model 2 achieved **`0.0084` 10-Decile PSI**, **`0.0151` Max Feature CSI**, **`41.24%` Gini**, **`30.07%` KS**, and strict `A → F` realized bad-rate monotonicity (`2.00% → 36.51%`). Active NPL knockouts (`816` accounts) defaulted at **`24.63%`** vs. **`7.97%`** for eligible accounts, validating the exclusion rule.
  - **Calibration Watch (`3 Amber`):** 2025 H2 macro softening pushed `E/O` to `0.784` (`0.821` Full Year) while **Calibration Slope stayed at `0.9735` (Green)**—confirming an intercept shift rather than model degradation. See [VALIDATION_SUMMARY_2025.md](VALIDATION_SUMMARY_2025.md) for full Grade `A–F` backtesting, monthly charts, and cohort breakdowns.

---

## 4. Key Findings & Benchmarks

1. **Transaction Behavior & Point-Spread Drivers:**
   Transaction History contributes **`50%`** of Model 1's optimal weight (`35%` CIC Bureau, `15%` Customer Info). In **`M3_Bal`** (`136` total point spread across 16 features), just five features drive over half of total score movement (`51.5%` weight share):

| Top `M3_Bal` Scorecard Drivers | Source Group | Min–Max Points | Point Spread | Weight Share |
| :--- | :--- | :---: | :---: | :---: |
| **`bal_to_monthly_outflow`** *(Cash runway)* | Transaction History | `21 – 46` | **25 pts** | **18.4%** |
| **`cic_num_dpd30_last_12m`** *(Past 30+ DPD count)* | CIC Bureau | `26 – 38` | **12 pts** | **8.8%** |
| **`nsf_count`** *(Bounced payment failures)* | Transaction History | `25 – 37` | **12 pts** | **8.8%** |
| **`dti_cic`** *(Bureau debt-to-income)* | Cross-Table Merged | `30 – 41` | **11 pts** | **8.1%** |
| **`cic_score`** *(External bureau score)* | CIC Bureau | `29 – 39` | **10 pts** | **7.4%** |

![Scorecard Feature Point Spread](docs/images/scorecard_point_spread.png)

2. **Compact 16-Feature `M3_Bal` Matches Complex ML Without Overfitting (and Beats `Model 1` by `+1.50 pp` OOT Gini):**

| Model / Benchmark (NB 4.2) | Features | Max VIF | Train Gini | OOS Gini | OOT Gini | OOT KS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M3_Bal`: Combined Scorecard (Promoted)** | **16** (`13/14` pillars) | **2.73** | 41.84% | **43.21%** | **40.62%** | **30.17%** |
| `M3`: Base Combined (`12/14` pillars) | 16 (`12/14` pillars) | 2.61 | 41.70% | 43.38% | 40.09% | 29.33% |
| Ref 1: L1 (Lasso) Logistic | 32 | 12.63 | 42.33% | 43.49% | 40.60% | 29.19% |
| Ref 2: L2 (Ridge) Logistic | 28 | 4.95 | 41.93% | 43.39% | 40.64% | 29.55% |
| Ref 3: HistGradientBoosting | 28 | — | 47.60% | 42.17% | 40.07% | 29.81% |

3. **Real Missing-Source Cohorts Behave Differently from Simulated Ablations:**
   Actual `No Txn` (New-to-Bank) borrowers default much more often (`10.88%` OOT) and show weaker bureau separation (`16.17%–16.76%` OOT Gini) than portfolio-wide ablation (`34.18%`). Calibrating `40/60/0` on actual `No Txn` Train rows (`8.77%` bad rate) fixes naive under-prediction (`6.15%` → `8.75%` continuous / `8.93%` integer OOT PD).

| Actual OOT Subpopulation | OOT Rows | Actual Bad Rate | Cohort-Cal Fallback PD | Full Blend PD | Fallback OOT Gini | Full Blend OOT Gini |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Complete (Has CIC & Txn)** | 21,407 | 7.10% | 6.24% | 6.24% | 39.65% | 39.65% |
| **Actual Thin-File (`No CIC`)** | 1,364 | 7.33% | 6.19% | 7.11% | 35.48% | 35.44% |
| **Actual New-to-Bank (`No Txn`)** | 901 | **10.88%** | **8.75%** | 9.07% | 16.17% | 16.76% |

> *Cohort Count Note:* The table above excludes **55 Q4 OOT customers** (`8` defaults) missing *both* CIC Bureau and Transaction History (out of `23,727` total Q4 OOT rows).

4. **Strong Stability Across Q4 Macro Shift:** Both integer scorecards score **Green** on 10-Decile OOT PSI (`0.00309` for `M3_Bal`; `0.00226` for `Model 1`, well below `0.10`), and **all 21 unique features** used across `Model 1` (15) and `Model 2` (16) have `OOT CSI <= 0.00373`. Q4's higher default rate (`7.27%` vs. `6.12%` Train) reflects a `-1.154 pt` Characteristic Points Shift on `M3_Bal` (led by `bal_to_monthly_outflow` at `-0.439 pts`) while **OOT Calibration Slope remained intact (`0.962` for `M3_Bal`; `0.972` for `Model 1`)**.

![5-Fold CV and Expanding-Window Monthly Stability](docs/images/cv_and_monthly_stability.png)

---

## 5. Final Scorecard Results, Risk Grades & Deployment Recommendation

### Champion Scorecard Comparison (Integer Points, `600 @ 50:1`, `PDO = 20`)

| Scorecard | Features | Observed Score Range *(Theoretical)* | Train Gini | OOS Gini | OOT Gini | OOT KS | OOS HL `p`-val *(OOT Cal. Slope)* | OOT 10-Decile PSI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 2: Combined `M3_Bal`** | 16 (`13/14` pillars) | `491 – 619` *(`485 – 621`)* | 41.80% | **43.19%** | **40.62%** | **30.00%** *(30.17% cont.)* | 0.5856 *(`Slope = 0.962`)* | **0.00309** (Green) |
| **Model 1: Separated Modular (`15/35/50`)** | 15 (`5+6+4`) | `495 – 613` *(`494 – 613`)* | 40.44% | **41.01%** | **39.12%** | **28.96%** *(29.23% cont.)* | 0.4817 *(`Slope = 0.972`)* | **0.00226** (Green) |

> *OOT Calibration Note:* Both scorecards pass OOS Hosmer-Lemeshow goodness-of-fit (`p = 0.5856 / 0.4817`). In Q4 OOT, `HL p = 0.0000` is driven purely by the portfolio-wide macro rate jump (`6.41%` implied PD vs. `7.27%` actual), while **OOT Calibration Slopes (`0.962` / `0.972`)** stay close to `1.00`, proving risk spacing across scores held intact.

### 20-Point PDO Risk Grade Gains Table (`Model 2: Combined M3_Bal`, Q4 OOT, Riskiest → Safest)

| Risk Grade | Implied PD Range | OOT Share | OOT Actual Bad Rate | Band Lift | Cumulative Bad Capture (Grade F up) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **F (`< 520`)** | `> 24.24%` | 2.21% | **36.76%** | 5.06x | **11.19%** |
| **E (`520–539`)** | `13.79% – 24.24%` | 6.44% | **18.93%** | 2.60x | **27.94%** |
| **D (`540–559`)** | `7.41% – 13.79%` | 16.48% | **10.20%** | 1.40x | **51.07%** |
| **C (`560–579`)** | `3.85% – 7.41%` | 33.29% | **6.55%** | 0.90x | **81.04%** |
| **B (`580–599`)** | `1.96% – 3.85%` | 33.22% | **3.59%** | 0.49x | **97.45%** |
| **A (`>= 600`)** | `<= 1.96%` | 8.37% | **2.22%** | 0.30x | **100.00%** |

> **Policy Concentration Takeaway:** Declining Grades **E–F (`Score < 540`)** affects only **`8.65%`** of Q4 applicants while avoiding **`27.94%`** of all defaults (a **`3.23x`** risk concentration).

![Score Distribution and Risk Grade Monotonicity](docs/images/score_dist_and_risk_grades.png)

### Worked Sample Applicant Comparison (`Model 2: Combined M3_Bal`)
Using the verified `score_customer()` baseline in [5. Scorecard_Conversion_and_Validation.ipynb](scripts/5.%20Scorecard_Conversion_and_Validation.ipynb), changing four core risk indicators from healthy modal behavior to financial distress drops an applicant by **-57 points** (from low-risk Grade B to High-Risk Grade E):

| Profile (`M3_Bal` Baseline) | `bal_to_monthly_outflow` | `cic_num_dpd30_last_12m` | `nsf_count` | `cic_score` | Total Score | Risk Grade | Implied PD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Healthy Modal Profile** | `> 4.98` (`46` pts) | `0` (`38` pts) | `0` (`37` pts) | `691–745` (`37` pts) | **591** | **B (580–599)** | **2.66%** |
| **Stressed Borrower** *(same baseline, 4 risk flags)* | `<= 0.96` (`21` pts) | `3+` (`26` pts) | `1+` (`25` pts) | `<= 561` (`29` pts) | **534** *(-57 pts)* | **E (520–539)** | **16.46%** |

### Recommended Production Strategy
- **Primary Scorecard:** Deploy **`Model 2 (M3_Bal)`** for general retail underwriting (`+1.50 pp` higher OOT Gini, single lookup table, and built-in `Missing` / `No Credit Card` bins).
- **Modular Alternative:** Use **`Model 1 (Separated 15/35/50)`** only when governance requires refreshing Customer, CIC, and Transaction sub-scorecards on separate timelines.
- **Missing-Source Routing (`No Txn` Applicants):** Scoring `No Txn` applicants with the full 3-source blend (allowing the `"Missing"` bin to apply its negative WoE penalty) retains slightly higher OOT Gini (`16.76%` vs. `16.17%`) and tracks actual risk (`9.07%` PD vs. `10.88%` actual), while the cohort-calibrated `40/60/0` fallback (`8.75%`–`8.93%` PD) fixes naive under-prediction.

---

## 6. Limitations, Risks & Ongoing Monitoring

- **Overlapping 12-Month Maturation Windows:** Because all snapshots come from `2024`, `Jan–Sep` Train outcomes overlap chronologically with `Oct–Dec` OOT snapshots; monthly expanding-window backtests (`Jul–Dec 2024`) should be read as retrospective stability checks rather than live monthly retraining simulations.
- **Q4 Macro Shift / Intercept Monitoring:** Default rates rose from `6.12%` (Train) to `7.27%` (Q4 OOT) despite Green PSI (`0.00309`), accompanied by a `-1.154 pt` characteristic shift. Monitor realized bad rates by Risk Grade quarterly and recalibrate the score-to-PD intercept if macro conditions worsen.
- **Weak Separation on `No Txn` (New-to-Bank) Accounts:** Because actual `No Txn` accounts carry a `10.88%` OOT default rate with only `16.17%–16.76%` Gini, apply tighter approval cutoffs or supplemental income/collateral verification for this segment.

---

## 7. Production Deliverables & Quick Start

### Deliverables (`data/scorecard/`, `scripts/` & Validation Reports)

| Deliverable | Contents & Purpose |
| :--- | :--- |
| [scorecard_model2_combined_m3.csv](data/scorecard/scorecard_model2_combined_m3.csv) | 16-feature `M3_Bal` points table (`88` bins) with exact DP `Lower_Bound` / `Upper_Bound` cutoffs |
| [scorecard_model1_separated_subscorecards.csv](data/scorecard/scorecard_model1_separated_subscorecards.csv) | 15-feature `S1`/`S2`/`S3` sub-scorecards (`83` bins) with exact bounds |
| [scorecard_risk_grades.csv](data/scorecard/scorecard_risk_grades.csv) | 20-point PDO Risk Grade definitions (`A`–`F`, Odds & PD ranges) |
| [scorecard_runtime_config.json](data/scorecard/scorecard_runtime_config.json) | Decoupled production configuration (Siddiqi constants, NPL rule, neutral fallbacks, Model 1 auto-routing roll-ups) |
| [Credit_Scorecard_Interactive.xlsx](data/scorecard/Credit_Scorecard_Interactive.xlsx) | Interactive dropdown calculator (`Overview`, `Combined_M3_Scorecard`, `Separated_Blend_Scorecard`, and lookup tabs supporting Full, Thin-File, and New-to-Bank modes) |
| [`scripts/predict.py`](scripts/predict.py) | Standalone production batch scoring CLI (raw CSVs → scores, grades, NPL knockouts, reason codes, bin IDs) |
| [VALIDATION_SUMMARY_2025.md](VALIDATION_SUMMARY_2025.md) | 2025 post-deployment 2nd-line validation report (`8 Green, 3 Amber, 0 Red` verdict, Grade `A–F` backtest & charts) |

### How to Reproduce & Use
1. **Re-run the development & validation pipeline:** Execute notebooks in sequence inside `scripts/`: **`1` → `2` → `3` → `4.1` & `4.2` → `5` → `6` → `7`**.
2. **Score raw batches via CLI:** Run `python scripts/predict.py` against `customer_info`, `cic_bureau`, and `transaction_history` CSVs (demonstrated in [6. Inference_and_Scoring.ipynb](scripts/6.%20Inference_and_Scoring.ipynb)).
3. **Score interactively in Excel:** Open [Credit_Scorecard_Interactive.xlsx](data/scorecard/Credit_Scorecard_Interactive.xlsx) (starts on the `Overview` tab) and pick applicant attributes from the yellow dropdowns.
4. **Score programmatically in Python:** Call `score_customer()` in [5. Scorecard_Conversion_and_Validation.ipynb](scripts/5.%20Scorecard_Conversion_and_Validation.ipynb) using either raw applicant values (`{"dti_cic": 0.049, ...}`) or formatted bin labels.
