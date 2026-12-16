# Credit Risk Scorecard Project — Audit Report

## Overview & Strengths
Overall, this project demonstrates strong credit-risk modeling discipline and closely follows Siddiqi (*Intelligent Credit Scoring*):
- **Leak-free temporal cleaning:** Post-snapshot CIC bureau reports (`+1` to `+3` days) are removed *before* deduplication, and the `train` / `oos` / `oot` split is locked upfront in Notebook 1.
- **Source independence:** `monthly_income_vnd` in Source 1 is kept free of `transaction_history` payroll imputation (`monthly_income_verified_vnd` is isolated to Combined modeling), and `card_utilization == -1.0` (*No Credit Card*) is separated from `NaN` (*No CIC Report*).
- **Diagnostic rigor:** Simpson's Paradox (`product_type` confounding on `limit_to_annual_income`, `debt_to_annual_income`, `inq_3m_to_12m`), 5-fold out-of-fold (OOF) stacking weights, exact Fisher-weighted Logistic VIF, and tie-aware `roc_curve` KS are all well-executed.

Below are the **errors, dubious methodological/theoretical points, inefficiencies, and recommendations** identified across the five notebooks (excluding Excel-related items).

---

## 1. Critical Errors & Deliverable Mismatches

### 1.1 Exported Scorecard CSVs Are Out-of-Sync with Champion Specs
- **Where:** `scripts/5. Scorecard_Conversion_and_Validation.ipynb` (Cell 18) and `data/scorecard/*.csv`.
- **Issue:** Sections 1–5 of Notebook 5 were re-run (`exec = 11..17`) after updating the champions to **16-feature `M3_Bal`** (`data/woe/model2_champion_spec.json`) and **15-feature Model 1** (`data/woe/model1_champion_spec.json`), **but the CSV export cell (Cell 18, `exec = 9`) was not re-run afterward**.
- **Impact:**
  - `data/scorecard/scorecard_model2_combined_m3.csv` still contains an older **11-feature** model instead of the promoted **16-feature `M3_Bal`** champion (`40.62%` OOT Gini).
  - `data/scorecard/scorecard_model1_separated_subscorecards.csv` still contains an older **12-feature (`4+4+4`)** model instead of the **15-feature (`5+6+4`)** champion (`39.12%` OOT Gini).

### 1.2 Model 1 "New-to-Bank (`No Txn`)" Fallback Under-Predicts Default Risk by ~30%–43%
- **Where:** `scripts/4.1 Model_1_Separated_Scorecards.ipynb` (Sections 3–4.2) and `scripts/5. Scorecard_Conversion_and_Validation.ipynb` (Section 2.2).
- **Issue:** Notebook 4.1 (Cell 16) states that dedicated 2-source fallback weights (`40/60/0` for `No Txn`) *"re-calibrate the score-to-PD level cleanly."* In fact, the fallback sets `w_Txn = 0` (discarding the negative WoE of missing transactions) while fitting its calibration intercept `c0` (`alpha_cal`, `gamma_cal`) on **all 57,198 Train rows** (`6.12%` default rate, 96.1% of whom have transactions) rather than on actual `No Txn` borrowers.
- **Evidence:** Actual New-to-Bank (`No Txn`, has CIC) borrowers are much riskier than active customers (`8.77%` default rate in Train, `10.88%` in OOT):

| Subpopulation | Actual Bad Rate | Model 1 Fallback (`40/60/0`) Implied PD | Model 1 Full (`15/35/50`) Implied PD | Model 2 (`M3_Bal`) Implied PD |
| :--- | :---: | :---: | :---: | :---: |
| **Train `No Txn`** (`n = 2,075`) | **8.77%** | **6.16%** *(under-predicted)* | 9.09% | 9.46% |
| **OOT `No Txn`** (`n = 901`) | **10.88%** | **6.15%** *(under-predicted)* | 9.07% | 9.48% |

- **Impact:** Scoring a New-to-Bank applicant with the `40/60/0` fallback awards **~12–14 excess points** (nearly a full 20-point Risk Grade too generous) and slightly lowers OOT Gini (`16.17%` vs. `16.76%`).

---

## 2. Theory & Logic Issues (Dubious Parts)

### 2.1 OOT Peeking During `M3_Bal` Feature-Swap Selection
- **Where:** `scripts/4.2 Model_2_Combined_Scorecards.ipynb` (Section 4.1, Cell 9).
- **Issue:** `Test A` and `Test B` evaluate 32+ candidate feature swaps directly on **`OOT Gini%`**, sort `test_b_df` by `OOT Gini%`, and promote `M3_Bal` over Base `M3` (`M3_Bal` wins on OOT `40.62%` vs. `40.09%`, whereas Base `M3` was slightly higher on OOS `43.38%` vs. `43.21%`).
- **Why it matters:** Using OOT performance to screen and rank model modifications compromises OOT as a strictly untouched final holdout.

### 2.2 Overlapping 12-Month Outcome Windows in "Expanding-Window Monthly Refits"
- **Where:** `scripts/4.1 Model_1_Separated_Scorecards.ipynb` (Section 5.2) and `scripts/4.2 Model_2_Combined_Scorecards.ipynb` (Section 6.2).
- **Issue:** Models are refitted on `Jan–Jun 2024` snapshots to score `Jul 2024` (and `Jan–Aug 2024` to score `Sep 2024`). Because `default_12m` measures 90+ DPD over the **12 months after `snapshot_date`**, `Jun 2024` outcomes would not be known until **June 2025**—long after `Jul 2024`. Likewise, `Jan–Sep 2024` Train outcome windows overlap chronologically with `Oct–Dec 2024` OOT snapshots.
- **Why it matters:** With only 12 months of cohorts in the dataset, overlapping performance windows are unavoidable, **but this maturation lag should be explicitly acknowledged** rather than framed as a realistic live monthly retraining loop.

### 2.3 `active_months` Denominator Edge Case in Transaction Features
- **Where:** `scripts/2. Feature_Engineering_and_Screening.ipynb` (Section 1.2, Cell 4).
- **Issue:** `avg_monthly_inflow`, `avg_monthly_outflow`, `avg_monthly_txn_count`, and `avg_monthly_loan_repay` divide 6-month cumulative sums by `active_months`. In this dataset, every customer with transactions has `active_months == 6` (making those averages `|r| = 1.000` duplicates of 6-month totals).
- **Why it matters:** In live production, a dormant customer who transacts in only 1 out of 6 months (`active_months = 1`) would have their 6-month spending/inflow divided by `1` instead of the 6-month window (`min(6, bank_tenure_months)`), inflating their apparent monthly cashflow by `6x`.

### 2.4 Statistically Indistinguishable Categorical Bins Left Unmerged
- **Where:** `scripts/3. Optimal_WoE_Binning.ipynb` (Cell 4 & Section 3, `apply_sep_to_cat=False`).
- **Issue:** Categorical variables bypass the `Chi-Square p <= 0.05` and `|ΔWoE| >= 0.10` adjacent-bin separation rules (`employment_type` has `Max Adj p = 0.8945`, `Min |dWoE| = 0.012`; `product_type` has `p = 0.6337`, `Min |dWoE| = 0.049`).
- **Why it matters:** In Notebook 5, those unmerged categories round to the **exact same integer points** anyway (`Mortgage_Loan = 39` and `Auto_Loan = 39` in Model 2; `Salaried_State = 119` and `Business_Owner = 119` in Model 1), adding redundant bins without adding predictive separation.

---

## 3. Code, Workflow & Presentation Issues

### 3.1 Rounded Display Labels vs. Exact Numeric Cutoffs & `score_customer()` Usability
- **Where:** `scripts/3. Optimal_WoE_Binning.ipynb` (`_fmt_num`) and `scripts/5. Scorecard_Conversion_and_Validation.ipynb` (Cells 2 & 18).
- **Issue:**
  1. Exported scorecard CSVs only include rounded display strings (`Bin_Label`) and omit the exact numeric `lo` / `hi` bounds from `woe_bin_rules.json`. For instance, `dti_cic` has an exact DP cutoff of `0.0476`, but its label is rounded to `<= 0.05` vs. `(0.05, 0.10]`, creating boundary ambiguity for values like `0.049` (`4.9%`).
  2. `score_customer()` in Notebook 5 only accepts pre-formatted `Bin_Label` strings (e.g., `{"dti_cic": "(0.05, 0.10]"}`) rather than raw customer feature values (`{"dti_cic": 0.049}`).

### 3.2 Fragile Float-Key Dictionary Mapping (`WoE.round(6)`)
- **Where:** `scripts/5. Scorecard_Conversion_and_Validation.ipynb` (`apply_scorecard_table` in Cell 4, and Section 5.3).
- **Issue:** Points are mapped by matching float WoE values rounded to 6 decimal places (`dict(zip(grp["WoE"].round(6), grp["Points"]))`). If any two bins (e.g., a `Missing` or `Special` bin and a `Regular` bin, or two categories) ever share the same WoE to 6 decimals, one silently overwrites the other.

### 3.3 Unlabeled Orphan Rows Retained in Cleaned Datasets
- **Where:** `scripts/1. Cleaning_Data_and_EDA.ipynb` (Sections 2 & 6).
- **Issue:** `2,500` customer IDs appear in `cic_bureau.csv` / `transaction_history.csv` but do not exist in `customer_info.csv` (no target label, snapshot date, or split). They are never filtered out before saving `data/cleaned/`, leaving `1,600` unused CIC rows and `32,204` unused transaction rows on disk.

### 3.4 Presentation, Naming & Execution-Order Glitches
- **Stale chart & section labels in Notebook 5:**
  - Cell 12 (line 483) hardcodes `"Model 1: Separated Modular (12 Feats)"` on a plot of the **15-feature** (`5+6+4`) Model 1.
  - Markdown headers and CSV filenames in Notebook 5 still refer to Model 2 as `"Combined M3"` (`12/14` pillars) rather than `"M3_Bal"` (`13/14` pillars, promoted in Notebook 4.2 Sections 5–6).
- **Non-sequential notebook execution:**
  - `scripts/2. Feature_Engineering_and_Screening.ipynb` has unrecorded execution counts (`exec=None`) on Cells 2 and 4.
  - `scripts/5. Scorecard_Conversion_and_Validation.ipynb` was executed out of order (`exec = 9, 12, 11, 13..17, 9, 10`).
- **Code duplication & workspace clutter:**
  - `fit_mle_logit`, `calc_ks`, `calc_gini`, and `calc_logistic_vif` are copy-pasted across Notebooks 4.1, 4.2, and 5.
  - `scripts/Cleaning_Data_and_EDA_scrap.ipynb` duplicates Notebook 1, and there is no root `README.md` or `requirements.txt`.

---

## 4. Prioritized Recommendations

1. **Re-run Notebook 5 Top-to-Bottom (`Restart & Run All`):**
   - Regenerate `scorecard_model2_combined_m3.csv` and `scorecard_model1_separated_subscorecards.csv` so they match the promoted **16-feature `M3_Bal`** and **15-feature Model 1** specs, and update the hardcoded `(12 Feats)` / `Combined M3` labels.
2. **Fix Model 1 Missing-Source (`No Txn`) Calibration:**
   - Either fit the `No Txn (40/60/0)` calibration intercept `c0` on actual `No Txn` Train rows (or include a missing-source indicator offset), **or** simply score missing-source customers with the full 3-source formula (`15/35/50`) where `S3_Transaction` naturally applies `"Missing"` bin points (`9.07%` implied PD vs. `10.88%` OOT bad rate, and `+0.59 pp` higher OOT Gini).
3. **Include Exact Numeric Bounds & Raw-Value Scoring:**
   - Add `Lower_Bound` and `Upper_Bound` columns from `woe_bin_rules.json` to the exported scorecard CSVs, replace `WoE.round(6)` float dictionary lookups with direct bin-index mapping, and upgrade `score_customer()` to accept raw applicant numbers/categories.
4. **Keep OOT Strictly Untouched During Feature Selection:**
   - In Notebook 4.2 Section 4.1 (`Test A` / `Test B`), rank candidate swaps strictly by **5-Fold In-Time CV Gini** (where `M3_Bal` already beats Base `M3`: `41.93%` vs. `41.87%`) and report OOT only in the final validation section.
5. **Clean Up Production Edge Cases & Repo Hygiene:**
   - Use `np.minimum(6, bank_tenure_months).clip(lower=1)` instead of `active_months` when normalizing 6-month cashflows; filter `cic_bureau` and `transaction_history` to `customer_info["customer_id"]` in Notebook 1; add a brief disclosure on the 12-month outcome maturation overlap; move shared helper functions into `scripts/utils.py`; remove `Cleaning_Data_and_EDA_scrap.ipynb`; and add a concise `README.md` + `requirements.txt`.
