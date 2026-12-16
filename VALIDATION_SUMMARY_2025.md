# Independent Model Validation Summary — 2025 Post-Deployment Monitoring Pack

This report summarizes the **2nd-Line Independent Model Validation** of the frozen 2024 retail credit scorecards—**Model 2 (`Combined M3_Bal`)** and **Model 1 (`Auto-Routed 3-Source Modular`)**—tested on **30,000 unseen 2025 originations** scored strictly from raw, label-free feeds via [`scripts/predict.py`](scripts/predict.py) ([6. Inference_and_Scoring.ipynb](scripts/6.%20Inference_and_Scoring.ipynb)) and audited against realized 12-month outcomes in [7. Independent_Model_Validation.ipynb](scripts/7.%20Independent_Model_Validation.ipynb).

> For full development methodology (`NB 1–5`), data cleaning, and feature selection rationale, see [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) and [DATA_DICTIONARY_SIMPLE.md](DATA_DICTIONARY_SIMPLE.md).

### Reader Context & Plain-English Key Terms

- **2025 Post-Deployment Monitoring Cohort:** Covers **30,000 booked retail originations** across Jan–Dec 2025 (`data/future_2025/`), reflecting observed 2025 portfolio dynamics—modest nominal income/limit growth, higher digital/credit-card origination volume, and mild H2 2025 credit-cycle softening—audited once 12-month outcomes matured.
- **Target & Score Scale:** Both models predict **12-month serious delinquency (`90+ DPD`, `default_12m = 1`)**. Higher integer scores mean **safer borrowers**: a score of **`600`** corresponds to `50:1` Good:Bad odds (`1.96%` PD), and every **`+20` points (`PDO = 20`)** doubles Good:Bad odds (roughly halving default probability).
- **Models & Three Data Sources:** **Model 2 (`Combined M3_Bal`)** blends `16` features across Customer Info (`S1`), CIC Credit Bureau (`S2`), and 6-month Bank Transactions (`S3`). **Model 1 (`Auto-Routed Modular`)** keeps three separate sub-scorecards (`S1`/`S2`/`S3`) and switches weights dynamically if a customer lacks a data source (`Full 15/35/50`, `Thin-File / No CIC 30/0/70`, `New-to-Bank / No Txn 40/60/0`, or `S1_Only`).
- **Two 2024 Baselines Used:** `2024 Train` (`Jan–Sep 2024`) anchors population stability (`PSI`/`CSI`), while `2024 Q4 OOT` (`Oct–Dec 2024`, held out completely untouched during training) serves as the unbiased benchmark for rank-ordering (`Gini`/`KS`) and calibration.

<details>
<summary>Metric & Credit-Risk Glossary (Click to expand plain-English definitions)</summary>

| Term / Metric | Plain-English Meaning |
| :--- | :--- |
| **PSI (Population Stability Index)** | Measures how much overall applicant scores shifted vs. `2024 Train` across 10 equal deciles (`< 0.10` stable/Green; `0.10–0.25` moderate/Amber; `>= 0.25` major/Red). |
| **CSI & Points-Shift** | **Characteristic Stability Index (CSI)** measures shift inside each individual feature; **Siddiqi Points-Shift** converts that shift into exact average score points gained or lost per feature. |
| **Gini & Tie-Aware KS** | Measures **rank-ordering** (how well higher scores separate non-defaulters from defaulters): $\text{Gini} = 2\cdot\text{AUC}-1$; **KS** is the maximum separation between cumulative Good and Bad curves, computed cleanly across tied integer scores. |
| **$E/O$ Ratio (Expected / Observed)** | Ratio of Mean Predicted PD to Realized Default Rate (`1.00` = exact match; **`< 1.00`** means realized defaults exceeded predictions, i.e., under-prediction). |
| **Calibration Intercept ($\alpha$) & Slope ($\beta$)** | Diagnostic logistic regression of realized defaults on predicted log-odds: $\beta \approx 1.0$ means risk ranking across grades held steady; $\alpha > 0$ with $\beta \approx 1.0$ indicates a parallel macro level shift rather than broken feature weights. |
| **Binomial `p`-value & Jeffreys 95% CI** | Tests per Risk Grade (`A–F`) whether realized default rate differs significantly from predicted PD, alongside an exact Bayesian Beta (`Jeffreys`) 95% confidence interval for the true default rate. |
| **Brier Score** | Mean squared error between predicted PD and realized `0/1` outcomes (**lower is better**). |
| **Active NPL Policy Knockout** | Customers already in **CIC Debt Group 3–5** (Substandard/Doubtful/Loss non-performing loans at scoring time) are automatically flagged `POLICY_DECLINE_NPL` by bank credit policy rather than graded alongside healthy borrowers. |

</details>

---

## Executive Validation Verdict

| Governance Outcome | Summary Result |
| :--- | :--- |
| **Overall Verdict** | **`CONDITIONALLY APPROVED — FIT FOR USE` (`8 Green`, `3 Amber`, `0 Red`)** |
| **Stability & Rank-Ordering** | **All Green:** Model 2 10-Decile PSI = **`0.0084`** (`< 0.10`), Max Feature CSI = **`0.0151`**, Full 2025 Gini = **`41.24%`** (exceeding 2024 Q4 OOT `40.62%`), and strict `A → F` bad-rate monotonicity (`2.00% → 36.51%`). |
| **Calibration Watch (`3 Amber`)** | Portfolio `E/O` ratio shifted from **`0.862`** (`2025 H1`) to **`0.784`** (`2025 H2`, `0.821` Full Year) and Binomial tests flagged `5/6` grades (`B–F`) as 2025 H2 default rates rose to `8.52%`. Crucially, **Calibration Slope remained `0.9735` (Green)**—confirming a **parallel macro level shift**, *not* scorecard weight breakdown. |
| **Required Action** | Continue live underwriting with both scorecards; maintain quarterly monitoring; schedule an **intercept-only PD recalibration review** (preserving all integer scorecard points) if **2026 Q1 `E/O` stays below `0.85`**. |

---

## 1. Production Parity & Policy Knockout Audit

Before testing 2025 outcomes, the validation pack verifies zero scoring implementation drift and validates the Active NPL exclusion boundary:

### Implementation Parity (`scripts/predict.py` vs. Development Notebooks)
- **Raw Q4 2024 Holdout Test (`NB 6`):** Stripped target labels from raw `data/*.csv` (`Oct–Dec 2024`) and executed [`scripts/predict.py`](scripts/predict.py) end-to-end (`1.84s` / `13,202` rows/sec).
- **Exact Match:** **`23,727 / 23,727` policy-eligible scores matched with `0` max point difference** for both Model 2 and Auto-Routed Model 1, **`601 / 601` active NPL knockouts matched**, and **`0` neutral fallbacks** were triggered.
- **Purpose (Implementation Testing / Parallel-Run UAT):**
  - *Why it is required:* Development spans 5 separate notebooks (`NB 1` cleaning → `NB 2` features → `NB 3` DP binning → `NB 4` modeling → `NB 5` scorecard points), whereas production executes one standalone script ([`scripts/predict.py`](scripts/predict.py)) on raw CSVs. Silent translation bugs (e.g., `<` vs. `<=` bin edge checks, missing `txn_status == "SUCCESS"` filters, wrong `bal_end` tie-breaking, or mixing declared vs. verified income in `dti_cic`) would shift scores without crashing.
  - *What each metric proves:* Stripping `default_12m`/`max_dpd_12m` proves zero reliance on outcome labels; `23,727 / 23,727` (`0` max point difference) proves exact math parity with `NB 5`; `601 / 601` confirms identical active NPL knockout detection; `0` neutral fallbacks verifies clean mapping into `woe_bin_rules.json`; and `13,202` rows/sec confirms batch speed before scoring `2025`.
- **Neutral Fallbacks Defined:**
  - *Safety mechanism:* Assigns a feature its neutral (`WoE = 0`) base share (`35` pts/feature in Model 2; `113` / `94` / `141` pts in Model 1 `S1` / `S2` / `S3`, stored in [`scorecard_runtime_config.json`](data/scorecard/scorecard_runtime_config.json)) instead of crashing or awarding `0` points (which would unfairly penalize an applicant by 35+ points).
  - *Trigger & alert:* Fires only on an unseen category or an unexpected null in one of the 3 required KYC fields without a trained `Missing` bin (`age`, `employment_type`, `product_type`), incrementing `n_neutral_fallbacks` as an upstream ETL drift alert.

### 2025 Batch Scoring, Auto-Routing & Policy Knockout Validation
Scoring the unseen `30,000`-customer 2025 cohort (`2.62s` / `11,443` rows/sec, `0` neutral fallbacks) while auditing realized `outcomes_2025.csv` confirms the credit policy knockout rule works cleanly:

| 2025 Policy Status (`cic_debt_group_current`) | Customers | Share | Defaults | Realized Default Rate | Mean Score (`M2`) | Mean Implied PD (`M2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ELIGIBLE` (Debt Group 1–2 / No CIC)** | 29,184 | 97.28% | 2,326 | **7.97%** | 571.4 | 6.54% |
| **`POLICY_DECLINE_NPL` (`Debt Group >= 3`)** | 816 | 2.72% | 201 | **24.63%** | 538.5 | 16.87% |

> **Model 1 Live Auto-Routing (`30,000` 2025 Applicants):** `Full (15/35/50)` routed **`26,348`** (`87.83%`), `Thin-File / No CIC (30/0/70)` routed **`2,023`** (`6.74%`), `New-to-Bank / No Txn (40/60/0)` routed **`1,520`** (`5.07%`), and `Customer Info Only (S1_Only)` routed **`109`** (`0.36%`). All downstream validation below evaluates strictly the **`29,184` policy-eligible accounts**.

<details>
<summary>Data Hygiene Guards & 2025 Portfolio Context</summary>

- `predict.py` automatically cleaned `95` post-snapshot CIC pulls, `85` duplicate CIC pulls, `1,260` duplicate transactions, `146` invalid job tenures, and `49` `< 1M` VND income unit-entry errors in the 2025 batch before binning.
- Across 2025, portfolio bad rates progressed from `6.12%` (2024 Train) and `7.27%` (2024 Q4 OOT) to `7.43%` in H1 2025 and `8.52%` in H2 2025 alongside modest nominal income/limit growth and higher digital/credit-card origination volume.

</details>

---

## 2. 2nd-Line Traffic-Light Monitoring Scorecard

In banking Model Risk Management (MRM), **Green / Amber / Red traffic lights** turn statistical monitoring metrics into clear governance actions:
- **Green (Pass / Healthy):** Metric stays within normal operating tolerance; continue live production use with routine quarterly monitoring.
- **Amber (Early Warning / Watch):** Moderate drift or PD gap detected without structural failure; model remains **fit for use**, but triggers closer investigation and an action plan (e.g., an intercept-only PD recalibration review if the gap persists).
- **Red (Breach / Escalation):** Material deterioration in stability, rank-ordering, or calibration; requires formal escalation to the Model Risk Committee and targeted recalibration, overrides, or full model redevelopment.

Thresholds follow standard banking Model Risk Validation criteria (`Green` / `Amber` / `Red`):

| Pillar | Metric | 2024 Q4 OOT Benchmark | Observed 2025 | Traffic-Light Threshold | Status |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **Stability** | Model 2 — `2025 Full` 10-Decile PSI (vs. 2024 Train) | `0.0034` | **`0.0084`** | `< 0.10` Green \| `0.10–0.25` Amber | **Green** |
| **Stability** | Model 2 — `2025 H2` 10-Decile PSI (vs. 2024 Train) | `0.0034` | **`0.0156`** | `< 0.10` Green \| `0.10–0.25` Amber | **Green** |
| **Stability** | Model 1 — `2025 Full` 10-Decile PSI (vs. 2024 Train) | `0.0026` | **`0.0052`** | `< 0.10` Green \| `0.10–0.25` Amber | **Green** |
| **Stability** | Max Feature CSI (`bal_to_monthly_outflow`) | `0.0037` | **`0.0151`** | `< 0.10` Green \| `0.10–0.25` Amber | **Green** |
| **Discrimination** | Model 2 — `2025 Full` Gini (%) | `40.62%` | **`41.24%`** *(`+0.62 pp vs. OOT`)* | Drop `< 3.0 pp` Green \| `3–5` Amber | **Green** |
| **Discrimination** | Model 1 — `2025 Full` Gini (%) | `39.02%` | **`40.76%`** *(`+1.74 pp vs. OOT`)* | Drop `< 3.0 pp` Green \| `3–5` Amber | **Green** |
| **Calibration** | Model 2 — Calibration Slope ($\beta$) | `0.9622` | **`0.9735`** | `0.85 – 1.15` Green | **Green** |
| **Calibration** | Model 2 — `2025 Full` Expected/Observed (`E/O`) | `0.882` | **`0.821`** | `0.85–1.15` Green \| `0.75–1.30` Amber | **Amber** |
| **Calibration** | Model 2 — `2025 H2` Expected/Observed (`E/O`) | `0.882` | **`0.784`** *(H1: `0.862`)* | `0.85–1.15` Green \| `0.75–1.30` Amber | **Amber** |
| **Calibration** | Model 2 — Grade `A–F` Binomial Test (`p < 0.01`) | H1 true \| H2 shift | **`5/6 Red`** *(H1 `2/6`, H2 `4/6`)* | `0 Red` Green \| Slope-checked | **Amber** |
| **Monotonicity** | Realized Bad-Rate Ordering (Grades `A → F`) | Strict Monotonic | **`M2=True \| M1=True`** | Strict `A <= B <= ... <= F` | **Green** |

> *Why `5/6 Red` Grades Roll Up to `Amber` in the Executive Verdict:* With `~9,000` accounts in mid-grades, exact Binomial tests flag even small macro rate upticks as `p < 0.01` ("statistical Red"). Governance pairs those grade tests with Calibration Slope (`0.9735`, Green) and escalates a KPI to `Red` only when both PD level *and* slope deteriorate.

---

## 3. Population Stability & Characteristic Points-Shift (`2024 Train → 2025`)

- **Score & Feature Stability:** Monthly `10-Decile PSI` stays tightly below `0.02` throughout all 12 months of 2025 (`0.00398` in H1 rising modestly to `0.01558` in H2 for Model 2), and all 16 Model 2 features remain deeply Green (`Max CSI = 0.01513`).
- **Exact Points-Shift Reconciliation:** The sum of feature-level point shifts (**`-1.889 pts`**) reconciles cleanly with the observed mean score drop from `573.3` (Train) to `571.4` (2025 Full, **`-1.891 pts`**). Deteriorating cash runway and payment distress—partially offset by `+5%` income/limit growth—explain the score shift:

| Top Drift Drivers (`M3_Bal`) | 2025 Full CSI | 2025 H2 CSI | Mean Shift (Full 2025) | Mean Shift (`2025 H2`) |
| :--- | :---: | :---: | :---: | :---: |
| **`bal_to_monthly_outflow`** *(Cash runway)* | 0.01513 | 0.02416 | **-0.822 pts** | -1.087 pts |
| **`nsf_count`** *(Bounced payment failures)* | 0.00828 | 0.01106 | **-0.217 pts** | -0.274 pts |
| **`salary_count`** *(6m salary deposit count)* | 0.00826 | 0.00888 | **-0.195 pts** | -0.203 pts |
| **`card_utilization`** *(Credit card balance/limit)* | 0.00811 | 0.01511 | **-0.170 pts** | -0.243 pts |
| **`cic_num_dpd30_last_12m`** *(30+ DPD count)* | 0.00380 | 0.00685 | **-0.156 pts** | -0.235 pts |
| **`dti_cic`** *(Bureau debt-to-income)* | 0.00546 | 0.01052 | **-0.155 pts** | -0.219 pts |
| **`bal_trend_3m`** *(3m balance momentum)* | 0.01008 | 0.01384 | **-0.147 pts** | -0.188 pts |
| **`income_per_dependent`** *(Wage inflation offset)* | 0.00544 | 0.00601 | **+0.130 pts** | +0.137 pts |

![2025 Monthly PSI and Siddiqi Points-Shift](docs/images/val2025_psi_and_points_shift.png)

---

## 4. Discrimination & Missing-Source Cohort Backtesting

### Overall & Half-Year Discrimination (`2024 → 2025`)
Both scorecards hold full rank-ordering power through the 2025 cycle (`Model 2` improves `+0.62 pp` over 2024 Q4 OOT on Full 2025, dipping mildly to `39.62%` in `2025 H2`—only `-1.00 pp` below Q4 OOT):

| Period | Eligible N | Realized Bad Rate | `M2` Gini | `M2` Tie-Aware KS | `M1` Gini *(Auto-Routed)* | `M1` Tie-Aware KS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2024 Train Baseline** | 57,198 | 6.12% | 41.80% | 30.52% | 40.43% | 29.22% |
| **2024 Q4 OOT (Benchmark)** | 23,727 | 7.27% | **40.62%** | 30.00% | **39.02%** | 29.48% |
| **2025 Full (Jan–Dec)** | 29,184 | **7.97%** | **41.24%** | **30.07%** | **40.76%** | **29.63%** |
| **2025 H1 (Jan–Jun)** | 14,742 | 7.43% | 42.77% | 32.33% | 42.30% | 31.31% |
| **2025 H2 (Jul–Dec)** | 14,442 | 8.52% | 39.62% | 28.38% | 39.16% | 28.25% |

> *Benchmark Note:* In NB 7, `2024 Q4 OOT` for Model 1 uses production auto-routing (`Full`, `ThinFile`, `NTB`, `S1_Only` per customer), giving `39.02%` Gini vs. `39.12%` when applying `Full (15/35/50)` uniformly across all rows in NB 5.

### 2025 Missing-Source Sub-Cohort Tracking (`n = 29,184` Eligible)
Model 2 retains a slight discrimination edge whenever transactions or bureau records exist, while Model 1's standalone `S1` scorecard rescues rank-ordering (`15.22%` Gini) on the small `0.37%` segment missing both sources:

| 2025 Eligible Sub-Cohort | N | Defaults | Bad Rate | `M2` Gini | `M1` Gini | `M2` KS | `M1` KS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full 3-Source (`15/35/50`)** | 25,571 | 1,991 | 7.79% | **42.21%** | 41.75% | 30.89% | 30.47% |
| **Thin-File / No CIC (`30/0/70`)** | 2,023 | 162 | 8.01% | **37.66%** | 37.13% | 27.57% | 29.18% |
| **New-to-Bank / No Txn (`40/60/0`)** | 1,481 | 164 | **11.07%** | **24.04%** | 18.82% | 19.12% | 14.88% |
| **Customer Info Only (`S1_Only`)** | 109 | 9 | 8.26% | 0.11% | **15.22%** | 19.00% | 22.33% |

> *Tiny-Sample Note (`S1_Only`):* Only `109` customers (`9` defaults, `0.37%` of eligible accounts) lack both CIC bureau and transaction feeds. Because `11` of Model 2's `16` features are missing here, Model 2's Gini (`0.11%`) has high small-sample variance, whereas Model 1's standalone `S1` sub-scorecard preserves useful separation (`15.22%`).

![2025 Monthly Gini and Tie-Aware KS Stability](docs/images/val2025_gini_ks_stability.png)

---

## 5. Grade `A–F` PD Backtesting & Calibration Diagnosis

### Model 2 (`M3_Bal`) Grade-by-Grade Realized vs. Predicted PD (`2025 Full`, `n = 29,184`)
Realized default rates remain **strictly monotonic** from Grade A (`2.00%`) to Grade F (`36.51%`, exact same strict monotonicity holds for Model 1: `1.83% → 34.88%`). Note that the `Light` column reflects per-grade statistical Binomial tests (`p < 0.01` under the H2 macro uptick on large sample sizes), which are classified as `Amber` at the portfolio governance level because rank-ordering (`Slope = 0.9735`) remains intact:

| Risk Grade | Count | Portfolio Share | Defaults | Mean Pred. PD | Realized Bad Rate | Diff (`Obs - Pred`) | Jeffreys 95% CI | Binomial `p` | Light |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (`>= 600`)** | 2,301 | 7.88% | 46 | 1.68% | **2.00%** | `+0.32 pp` | `[1.49%, 2.63%]` | 0.2237 | **Green** |
| **B (`580–599`)** | 9,322 | 31.94% | 360 | 2.93% | **3.86%** | `+0.93 pp` | `[3.48%, 4.27%]` | 0.0000 | Red |
| **C (`560–579`)** | 9,771 | 33.48% | 674 | 5.45% | **6.90%** | `+1.45 pp` | `[6.41%, 7.41%]` | 0.0000 | Red |
| **D (`540–559`)** | 5,151 | 17.65% | 595 | 9.95% | **11.55%** | `+1.60 pp` | `[10.70%, 12.45%]` | 0.0002 | Red |
| **E (`520–539`)** | 2,020 | 6.92% | 425 | 18.05% | **21.04%** | `+2.99 pp` | `[19.30%, 22.86%]` | 0.0006 | Red |
| **F (`< 520`)** | 619 | 2.12% | 226 | 30.30% | **36.51%** | `+6.21 pp` | `[32.79%, 40.36%]` | 0.0010 | Red |

### Portfolio Calibration Diagnostics (`E/O`, Intercept & Slope)
*(Lower `Brier Score` indicates higher probability accuracy; ideal calibration has `E/O = 1.00`, $\alpha = 0$, and $\beta = 1.00$.)*

| Cohort | N | Pred. PD | Obs. Bad Rate | `E/O` Ratio | Cal. Intercept ($\alpha$) | Cal. Slope ($\beta$) | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 2 — 2024 Q4 OOT** | 23,727 | 6.41% | 7.27% | 0.882 | +0.0508 | **0.9622** | 0.06368 |
| **Model 2 — 2025 Full** | 29,184 | 6.54% | 7.97% | **0.821** | +0.1613 | **0.9735** | 0.06940 |
| **Model 2 — 2025 H1** | 14,742 | 6.40% | 7.43% | 0.862 | +0.1843 | **1.0065** | 0.06484 |
| **Model 2 — 2025 H2** | 14,442 | 6.68% | 8.52% | **0.784** | +0.1340 | **0.9401** | 0.07405 |
| **Model 1 — 2025 Full** | 29,184 | 6.57% | 7.97% | **0.825** | +0.1764 | **0.9825** | 0.06973 |

![2025 Grade A-F Calibration and Monthly PD Tracking](docs/images/val2025_calibration_backtest.png)

**Why the `3 Amber` Calibration Flags Do Not Require Redevelopment:**
1. **Slope Stays Near `1.00`:** `Cal_Slope_b = 0.9735` (Model 2) and `0.9825` (Model 1) confirm the relative log-odds spacing between low-risk and high-risk borrowers held completely intact across 2025.
2. **Parallel Intercept Shift:** As 2025 H2 macro softening lifted realized defaults from `7.43%` (H1) to `8.52%` (H2), `E/O` dropped from `0.862` to `0.784`. Adjusting only the score-to-PD intercept (`Offset`)—without touching any feature weights or integer bin points—is sufficient if `2026 Q1 E/O` remains below `0.85`.
