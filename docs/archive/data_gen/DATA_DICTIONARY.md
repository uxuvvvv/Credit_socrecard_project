# Credit Scorecard Dataset — Data Dictionary (100k Scale, ~70% AUC)

This dataset is designed for retail credit risk scorecard modeling (**A-Score** and **B-Score**) in a Vietnam banking context (CIC debt groups 1–5, VND currency). It is generated reproducibly by `data_gen.py` (`SEED = 42`) using a vectorized structural causal model covering **100,000 unique `customer_id`s** across three CSV sources, calibrated to realistic post-approval scorecard difficulty (**~70% AUC**), with partial ID overlap, appropriate nulls, mild ETL inconsistencies, weak/noise features, and bias/low-sample non-monotonic variables.

---

## 1. Dataset Overview & ID Overlap Matrix

| File | Granularity | Total Rows | Unique `customer_id` | Columns | Size | Primary / Foreign Key |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `data/customer_info.csv` | 1 row per booked customer (Master Spine) | 97,500 | 97,500 | 21 | 15.14 MB | `customer_id` (PK) |
| `data/cic_bureau.csv` | Bureau pull records (~0.30% dup earlier pulls) | 93,939 | 93,659 | 22 | 10.45 MB | `customer_id` (FK — dedup by latest `cic_report_date`) |
| `data/transaction_history.csv` | 6-month pre-snapshot ledger (~0.15% dup `txn_id`) | 2,763,408 | 94,987 | 10 | 253.13 MB | `txn_id` (dedup first), `customer_id` (FK) |

### Cross-File `customer_id` Overlap (Union = 100,000 Unique Customers)

| Membership Across the 3 CSVs | Unique Customers | Share of 100k | Realistic Banking Interpretation |
| :--- | ---: | ---: | :--- |
| All 3 files (`cust` ∩ `cic` ∩ `txn`) | 88,459 | 88.46% | Active booked credit customers with CIC hit & transaction history |
| `customer_info` + `cic_bureau` only | 3,600 | 3.60% | Booked credit customers with dormant checking/card activity (0 txns in 6m) |
| `customer_info` + `transaction_history` only | 5,228 | 5.23% | **Thin-File / New-to-Credit (NTC)** booked customers (no CIC record) |
| `customer_info` only | 213 | 0.21% | Thin-file and dormant booked customers |
| `cic_bureau` only *(not in master)* | 1,200 | 1.20% | Rejected / withdrawn loan applicants whose CIC was pulled but never booked |
| `transaction_history` only *(not in master)* | 900 | 0.90% | Deposit-only (CASA) retail customers with no credit product |
| `cic_bureau` + `transaction_history` only *(not in master)* | 400 | 0.40% | ETL sync gap / recently closed credit accounts missing from master snapshot |
| **Total Unique `customer_id`** | **100,000** | **100.00%** | |

### Recommended Join & Modeling Workflow
1. **Deduplicate before joining:**
   - `cic_bureau.csv`: audit/handle `cic_report_date > snapshot_date`, then keep latest pull per `customer_id` (`sort_values("cic_report_date").drop_duplicates("customer_id", keep="last")`).
   - `transaction_history.csv`: `drop_duplicates("txn_id")`, then aggregate by `customer_id`.
2. **LEFT JOIN onto `customer_info.csv`:**
   ```text
   customer_info.csv (97,500 booked customers with default_12m target)
      ├── LEFT JOIN dedup(cic_bureau.csv) ON customer_id
      └── LEFT JOIN agg(dedup(transaction_history.csv)) ON customer_id
   ```
3. **A-Score vs. B-Score & OOT Split:**
   - **A-Score:** `customer_info.csv` + `cic_bureau.csv`
   - **B-Score:** `customer_info.csv` + `cic_bureau.csv` + aggregated `transaction_history.csv`
   - **Dev vs. OOT Split:** Jan–Sep 2024 (`snapshot_date <= 2024-09-30`, **6.47%** bad rate) for Development; Oct–Dec 2024 (**7.56%** bad rate) for Out-Of-Time validation.
   - **Anti-Leakage Warning:** Never use `max_dpd_12m` as a predictor — it is a future 12-month outcome column used to construct `default_12m`.

---

## 2. Table 1: `data/customer_info.csv` (Master Customer Profile & Target)

| Column | Type | Canonical Values / Range | Missing % | Description & Notes |
| :--- | :--- | :--- | :---: | :--- |
| `customer_id` | string | `CUST_000001` – `CUST_100000` (97,500 subset) | 0.00% | Primary key for booked credit portfolio. |
| `snapshot_date` | date | `2024-01-31` – `2024-12-31` (month-ends) | 0.00% | Observation / scoring cut-off date. |
| `age` | int | `20` – `65` | 0.00% | Customer age in years. **Non-monotonic (J-shape):** drops 20→56, ticks up in senior tail 57–65. |
| `gender` | string | `M`, `F` *(~1.4% formatting drift)* | 0.00% | Gender (noise variable, IV ≈ 0.00). Contains variants (`Male`, `Female`, `m`, `f`, whitespace). |
| `marital_status` | string | `Single`, `Married`, `Divorced`, `Widowed` | ~3.0% | Marital status (conditioned on `age`). |
| `num_dependents` | float (int) | `0` – `5` | ~3.0% | Number of dependents. **Weak & non-monotonic** with low-sample tail wobble at `4`–`5`. |
| `education_level` | string | `High_School`, `College`, `Bachelor`, `Postgraduate` | ~4.5% | Highest completed education level (age-constrained). |
| `region` | string | `HCMC`, `Hanoi`, `Da_Nang`, `Tier2_South`, `Tier2_North`, `Central` *(~1.0% drift)* | ~1.0% | Geographic region. Contains mild aliases (`HCM`, `Ho Chi Minh`, `hcmc`, `Ha Noi`, `HN`, `hanoi`). |
| `housing_status` | string | `Own_Outright`, `Mortgage`, `Rent`, `Living_With_Family` | ~2.5% | Housing status (conditioned on `age` and income). |
| `employment_type` | string | `Salaried_Private`, `Salaried_State`, `Self_Employed`, `Freelance_Gig`, `Business_Owner` *(~0.7% drift)* | 0.00% | Employment category. Contains mild variants (`salaried_private`, `Salaried Private`, `Self Employed`). |
| `occupation_sector` | string | 10 sectors (`Manufacturing`, `Retail_Trade`, `IT_Tech`, `Finance_Banking`, `Healthcare_Edu`, `Logistics_Transport`, `Construction_RE`, `Hospitality_Tourism`, plus rare `Agriculture_Fishery` ~1.0% & `Arts_Media` ~0.8%) | ~3.5% | **Weak variable** (IV ≈ 0.014) with 2 low-sample niche sectors requiring coarse-classing. |
| `employment_tenure_months` | float (int) | `3` – `564` *(~0.23% `-1` sentinel; ~0.27% career-bound typos)* | ~4.3% | Months at current job. Missingness is MAR (higher for `Freelance_Gig` / `Self_Employed`). |
| `monthly_income_vnd` | float (int) | `5,500,000` – `180,000,000` *(~0.17% unit glitches)* | ~2.0% | Declared gross monthly income in VND. Rare `0.001x` or `10x` entry glitches. |
| `bank_tenure_months` | int | `6` – `180` | 0.00% | Relationship tenure with our bank in months (`<= (age - 18) * 12`). |
| `num_bank_products` | int | `1` – `5` | 0.00% | **Weak variable** (IV ≈ 0.004): count of products held with our bank (cross-sell depth). |
| `application_channel` | string | `Mobile_App`, `Branch`, `Sales_Agent`, `Partner_POS`, `Website` | 0.00% | **Weak variable** (IV ≈ 0.001–0.005): origination acquisition channel. |
| `preferred_contact_channel` | string | `App_Push`, `SMS`, `Email`, `Phone_Call` | ~2.0% | **Pure noise variable** (IV ≈ 0.000): marketing contact preference (should be screened out). |
| `product_type` | string | `Credit_Card`, `Unsecured_Loan`, `Auto_Loan`, `Mortgage_Loan` | 0.00% | Primary credit facility at our bank. |
| `existing_credit_limit_vnd` | int | `>= 10,000,000` | 0.00% | Credit limit / loan size at our bank in VND (confounded by secured vs. unsecured `product_type`). |
| `max_dpd_12m` | int | `0`, `15`, `30`, `60`, `90`, `120`, `150`, `180` | 0.00% | **[Outcome Only — Exclude from Features]** Max DPD over the 12 months *after* `snapshot_date`. |
| `default_12m` | int | `0` (Good), `1` (Bad) | 0.00% | **[Target Variable]** `1` iff `max_dpd_12m >= 90`. Overall booked bad rate: **6.74%** (6,575 bads). |

---

## 3. Table 2: `data/cic_bureau.csv` (Vietnam CIC Credit Bureau Snapshot)

| Column | Type | Canonical Values / Range | Missing % (within table) | Description & Notes |
| :--- | :--- | :--- | :---: | :--- |
| `customer_id` | string | 93,659 unique IDs (93,939 rows) | 0.00% | Foreign key. Includes 280 duplicate earlier-pull rows (`0.30%`) and 1,600 unmatched IDs. |
| `cic_report_date` | date | Typically `[snapshot_date - 14d, snapshot_date]` | 0.00% | Pull date (~0.32% late batch pulls 1–3 days *after* `snapshot_date`). |
| `cic_score` | float (int) | `350` – `850` | ~2.25% | Bureau credit score (higher = safer). Null when unscorable / thin file. |
| `cic_debt_group_current` | int | `1`, `2`, `3`, `4`, `5` | 0.00% | Current CIC debt group (`1`=Standard, `2`=Special Mention 10–90 DPD, `3–5`=NPL >90 DPD). |
| `cic_worst_debt_group_12m` | int | `1` – `5` | 0.00% | Worst CIC debt group in last 12 months (`>= cic_debt_group_current`). |
| `cic_worst_debt_group_36m` | int | `1` – `5` | 0.00% | Worst CIC debt group in last 36 months (`>= cic_worst_debt_group_12m`). |
| `cic_num_active_loans` | int | `0` – `6` | 0.00% | Active installment loans across all credit institutions. |
| `cic_num_credit_cards` | int | `0` – `6` | 0.00% | Active credit cards across all FIs. **Non-monotonic (U-shape + small affluent tail at `6`).** |
| `cic_num_credit_institutions` | int | `1` – `7` | 0.00% | Number of distinct reporting banks / finance companies. |
| `cic_num_closed_accounts_36m` | int | `0` – `8` | 0.00% | **Weak variable** (IV ≈ 0.002): count of closed/paid-off credit lines in past 36 months. |
| `cic_guarantee_flag` | int | `0`, `1` | 0.00% | **Weak variable** (IV ≈ 0.0004): indicator (~4%) of acting as guarantor/co-signer on another loan. |
| `cic_card_limit_vnd` | float (int) | `>= 10,000,000` or `NaN` | **~21.8%** | Combined revolving card limit. **Structural null** when `cic_num_credit_cards == 0`. |
| `cic_card_balance_vnd` | float (int) | `>= 0` or `NaN` | **~21.8%** | Combined credit card balance. **Structural null** when `cic_num_credit_cards == 0`. |
| `cic_total_credit_limit_vnd` | float (int) | `>= 5,000,000` | 0.00% | Combined limits across all banks (~0.27% below internal limit due to T+30 reporting lag). |
| `cic_total_outstanding_debt_vnd` | float (int) | `>= 0` | 0.00% | Total outstanding balance across all loans and cards in VND. |
| `cic_credit_utilization_ratio` | float | `0.00` – `1.22` | 0.00% | `outstanding_debt / total_limit` (~0.37% exceed `1.00` due to over-limit interest/fees). |
| `cic_monthly_debt_obligation_vnd` | float (int) | `>= 0` | ~2.0% | Estimated total monthly debt service across all FIs. |
| `cic_num_inquiries_3m` | int | `0` – `10` | 0.00% | Hard bureau inquiries in past 3m. **Non-monotonic (rate-shopping bias):** rises `0→3`, dips at `4–6` (prime mortgage/auto shoppers), spikes at `7+` (tiny sample). |
| `cic_num_inquiries_12m` | int | `>= cic_num_inquiries_3m` | 0.00% | Hard bureau inquiries in past 12 months. |
| `cic_months_since_oldest_account` | float (int) | `6` – `564` | ~1.5% | Age of oldest reported CIC credit line in months. |
| `cic_num_dpd30_last_12m` | int | `0` – `10` | 0.00% | Count of 30+ DPD events in past 12 months. |
| `cic_has_npl_history_36m` | int | `0`, `1` | 0.00% | `1` iff `cic_worst_debt_group_36m >= 3`. |

---

## 4. Table 3: `data/transaction_history.csv` (6-Month Pre-Snapshot Ledger)

| Column | Type | Canonical Values / Range | Missing % | Description & Notes |
| :--- | :--- | :--- | :---: | :--- |
| `txn_id` | string | `TXN_00000001` – `TXN_02759269` | 0.00% | Transaction ID (~0.15% exact duplicate ETL re-ingestion rows). |
| `customer_id` | string | 94,987 unique IDs | 0.00% | Foreign key (includes 1,300 unmatched deposit-only / ETL-gap IDs). |
| `txn_date` | date | `[snapshot_date - 180d, snapshot_date - 1d]` | 0.00% | Strictly before `snapshot_date` (zero temporal leakage). |
| `txn_type` | string | `SALARY_CREDIT`, `TRANSFER_IN`, `CASH_DEPOSIT`, `LOAN_REPAYMENT`, `LIVING_EXPENSE`, `TRANSFER_OUT`, `CASH_ADVANCE_ATM`, `HIGH_RISK_SPEND`, `LATE_FEE_CHARGE` | 0.00% | Transaction category. `LATE_FEE_CHARGE` triggers 2–5 days after a failed `LOAN_REPAYMENT`. |
| `direction` | string | `CREDIT`, `DEBIT` | 0.00% | Cashflow direction. |
| `channel` | string | `AUTO_DEBIT`, `MOBILE_APP`, `POS`, `ONLINE_ECOM`, `ATM`, `BRANCH` *(~1.0% casing drift)* | ~1.5% | Execution channel (null on legacy batch postings; mild `mobile_app`, `MOBILE`, `pos` variants). |
| `amount_vnd` | int | `>= 100,000` | 0.00% | Positive transaction amount in VND. |
| `txn_status` | string | `SUCCESS`, `FAILED_NSF` | 0.00% | Settlement status (`FAILED_NSF` when balance is insufficient for scheduled debits). |
| `balance_after_txn_vnd` | float (int) | `>= 0` | ~0.8% | Chronological running account balance in VND after the transaction. |
| `is_international_txn` | int | `0`, `1` | 0.00% | **Weak variable** (aggregated count IV ≈ 0.0005): cross-border indicator (~3.2% of POS/ECOM txns). |

---

## 5. Non-Monotonic Variables & Scorecard Binning Challenges

These variables intentionally exhibit non-monotonic default-rate profiles caused by realistic banking selection biases and small-sample tail noise—ideal for practicing WoE fine-classing, coarse-classing, and monotonicity enforcement:

| Variable | Pattern | Root Cause | Observed Default Rate Curve |
| :--- | :--- | :--- | :--- |
| `age` | **J-shape** | Pre-retirement income squeeze + smaller senior cohort (`57–65`, ~2.1% of portfolio) | `20–25`: 10.22% → `26–32`: 7.79% → `33–40`: 6.13% → `41–48`: 4.55% → `49–56`: **3.82%** → `57–65`: **4.30%** |
| `cic_num_credit_cards` | **U-shape + small affluent tail** | 0 cards = thin-revolving risk; 1–2 = prime; 3–5 = over-extension; 6 cards = tiny wealthy cohort (195 rows) | `0`: 8.15% → `1`: 6.55% → `2`: **5.98%** → `3`: 6.39% → `4`: 6.53% → `5`: 7.23% → `6`: **1.03%** *(n=195)* |
| `cic_num_inquiries_3m` | **Rate-shopping dip + tiny tail** | Prime Mortgage/Auto borrowers shop 4–6 banks simultaneously, pulling down risk at 4–6 inquiries; `7+` has tiny sample (20 rows) | `0`: 5.19% → `1`: 7.19% → `2`: 10.27% → `3`: **14.04%** → `4`: **9.44%** → `5`: **8.99%** → `6`: **6.79%** → `7+`: **25.00%** *(n=20)* |
| `num_dependents` | **Low-sample tail wobble** | Subtle risk rise `1→3` with noisy reversal across rare tails `4` (1,489 rows) and `5` (333 rows) | `0`: 6.79% → `1`: 6.53% → `2`: 6.55% → `3`: 7.83% → `4`: **7.52%** → `5`: **8.11%** |
| `occupation_sector` | **Rare category instability** | Two niche categories have <1% share (`Agriculture_Fishery` n=955, `Arts_Media` n=781) | Requires merging small categories during WoE coarse-classing |

---

## 6. Built-In Data Quality Quirks (Cleaning Checklist)

| Category | Table | Observed Rate | Recommended Cleaning Action |
| :--- | :--- | :---: | :--- |
| Categorical casing / alias drift (`gender`, `region`, `employment_type`, `channel`) | `cust`, `txn` | 0.7% – 1.4% | Strip whitespace and normalize aliases/casing |
| Duplicate records (`cic_bureau` earlier pulls; `txn_id` re-ingestion) | `cic`, `txn` | 0.30% / 0.15% | Dedup CIC keeping latest `cic_report_date`; dedup transactions on `txn_id` |
| Legacy unknown sentinel (`employment_tenure_months == -1`) | `cust` | ~0.23% | Replace `< 0` with `NaN` |
| Career-bound typo (`employment_tenure_months > (age - 18) * 12`) | `cust` | ~0.27% | Cap at `(age - 18) * 12` |
| Income unit glitch (`< 1M VND` or `> 250M VND`) | `cust` | ~0.17% | Winsorize / set to `NaN` and cross-check against `SALARY_CREDIT` inflow |
| Income vs. actual salary drift | `cust` vs `txn` | ~1.50% | Engineer `actual_inflow_to_declared_income` ratio |
| Over-limit CIC utilization (`> 1.00`, up to `1.22`) | `cic` | ~0.37% | Keep or cap at `1.20` (genuine distressed-account signal) |
| CIC T+30 limit reporting lag (`cic_total_limit < existing_limit`) | `cic` vs `cust` | ~0.27% | Use `max(cic_total_limit, existing_limit)` for share-of-wallet |
| Late CIC batch pull (`cic_report_date > snapshot_date`, +1 to +3 days) | `cic` vs `cust` | ~0.32% | Audit/exclude if enforcing strict point-in-time cut-off |

---

## 7. Verified Information Value (IV) Spectrum & ~70% AUC Benchmarks

### Representative IV Distribution (After Standard Cleaning)
- **Strong (IV ≥ 0.30):** `avg_bal_to_income` (0.381), `net_cf_ratio` (0.376)
- **Medium (0.10 ≤ IV < 0.30):** `cic_score` (0.257), `cic_credit_utilization_ratio` (0.240), `cic_worst_debt_group_12m` (0.233), `cic_debt_group_current` (0.173), `dti_cic` (0.114)
- **Weak (0.02 ≤ IV < 0.10):** `age` (0.094), `monthly_income_vnd` (0.090), `employment_tenure_months` (0.083), `housing_status` (0.078), `employment_type` (0.077), `late_fee_cnt_6m` (0.073), `high_risk_ratio` (0.069), `cash_adv_ratio` (0.068), `cic_num_inquiries_3m` (0.067), `product_type` (0.042)
- **Very Weak / Noise (IV < 0.02 — screen-out / coarse-class candidates):** `cic_num_credit_cards` (0.017), `occupation_sector` (0.014), `num_bank_products` (0.004), `num_dependents` (0.003), `cic_num_closed_accounts_36m` (0.002), `application_channel` (0.001), `intl_txn_cnt_6m` (0.0005), `cic_guarantee_flag` (0.0004), `preferred_contact_channel` (0.0000), `gender` (0.0000)

### Baseline Logistic Regression Benchmark (Unbinned Raw Features)
| Model Scope | Dev AUC (Jan–Sep) | Dev Gini | OOT AUC (Oct–Dec) | OOT Gini |
| :--- | :---: | :---: | :---: | :---: |
| **A-Score** (`customer_info` + `cic_bureau`) | **0.6950** | 0.3900 | **0.6871** | 0.3743 |
| **B-Score** (`customer_info` + `cic_bureau` + `transaction_history`) | **0.7198** | 0.4397 | **0.7081** | 0.4161 |
