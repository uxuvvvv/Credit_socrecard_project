"""
Synthetic Credit Scorecard Dataset Generator (A-Score & B-Score, 100k Scale)
============================================================================
Generates 3 logically consistent, production-realistic CSV files joinable on
`customer_id`, covering 100,000 unique customers across the union of all 3 files:
  1. data/customer_info.csv       - Master booked portfolio (97,500 customers) + 12m target
  2. data/cic_bureau.csv          - Vietnam CIC bureau snapshot (~93.6k unique IDs + ~0.3% dup pulls)
  3. data/transaction_history.csv - 6-month pre-snapshot ledger (~94.8k unique IDs, ~2.78M rows)

Key modeling characteristics:
  - Realistic retail scorecard difficulty: calibrated to ~7.5% bad rate with
    A-Score AUC ~0.68-0.70 and B-Score AUC ~0.71-0.73 (reflecting post-approval
    selection and genuine unobserved future shocks).
  - Includes realistic weak / near-noise variables (for IV feature screening).
  - Includes realistic non-monotonic variables caused by banking biases and low
    sample sizes (J-shaped senior age tail, U-shaped credit card count, prime
    mortgage/auto rate-shopping bias in 3m inquiries, product-mix confounding in
    existing credit limit, and small-sample tail noise in dependents & sectors).
  - Partial cross-file ID overlap, appropriate missing values, and mild ETL
    inconsistencies while keeping underlying economic relationships logical.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
import numpy as np
import pandas as pd


SEED = 42
N_TOTAL_UNIQUE = 100_000
N_BOOKED_MASTER = 97_500   # Exist in customer_info.csv
N_CIC_ONLY = 1_200         # Rejected / withdrawn applicants: CIC only
N_TXN_ONLY = 900           # Deposit-only / legacy retail: Txn only
N_CIC_TXN_ONLY = 400       # ETL sync gap / closed credit: CIC + Txn only

OUTPUT_DIR = Path(__file__).resolve().parents[3] / "data"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def sample_categorical_matrix(rng: np.random.Generator, probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Vectorized row-wise categorical sampling from an (N, K) probability matrix."""
    cdf = np.cumsum(probs, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random((probs.shape[0], 1))
    idx = (u > cdf).sum(axis=1)
    idx = np.clip(idx, 0, len(labels) - 1)
    return labels[idx]


def generate_population(rng: np.random.Generator, n: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Vectorized generation of 100,000 customers and latent structural drivers."""
    customer_ids = np.array([f"CUST_{i:06d}" for i in range(1, n + 1)], dtype=object)

    # 12 monthly observation snapshots across 2024
    month_ends = pd.date_range("2024-01-31", "2024-12-31", freq="ME")
    cohort_idx = rng.integers(0, len(month_ends), size=n)
    snapshot_dates = month_ends[cohort_idx]

    # Age: 20 to 65, right-skewed around mid-30s (small senior tail >= 58)
    age = np.clip(np.round(rng.gamma(shape=14.0, scale=2.5, size=n)), 20, 65).astype(int)
    gender = rng.choice(np.array(["M", "F"], dtype=object), size=n, p=[0.52, 0.48])

    regions = np.array(["HCMC", "Hanoi", "Da_Nang", "Tier2_South", "Tier2_North", "Central"], dtype=object)
    region = rng.choice(regions, size=n, p=[0.28, 0.24, 0.08, 0.16, 0.14, 0.10])

    # Education level conditioned on age
    edu_labels = np.array(["High_School", "College", "Bachelor", "Postgraduate"], dtype=object)
    edu_probs = np.tile(np.array([0.20, 0.22, 0.46, 0.12]), (n, 1))
    edu_probs[age < 25] = np.array([0.24, 0.28, 0.46, 0.02])
    edu_probs[age < 22] = np.array([0.55, 0.35, 0.10, 0.00])
    education = sample_categorical_matrix(rng, edu_probs, edu_labels)

    # Marital status conditioned on age
    ms_labels = np.array(["Single", "Married", "Divorced", "Widowed"], dtype=object)
    ms_probs = np.tile(np.array([0.08, 0.76, 0.11, 0.05]), (n, 1))
    ms_probs[age <= 45] = np.array([0.15, 0.77, 0.07, 0.01])
    ms_probs[age <= 30] = np.array([0.46, 0.51, 0.03, 0.00])
    ms_probs[age <= 24] = np.array([0.84, 0.15, 0.01, 0.00])
    marital_status = sample_categorical_matrix(rng, ms_probs, ms_labels)

    # Number of dependents (0..5, with small-sample tail at 4 and 5)
    dep_labels = np.array([0, 1, 2, 3, 4, 5], dtype=int)
    dep_probs = np.tile(np.array([0.45, 0.35, 0.15, 0.04, 0.008, 0.002]), (n, 1))
    dep_probs[marital_status == "Single"] = np.array([0.84, 0.13, 0.028, 0.002, 0.00, 0.00])
    m_married = marital_status == "Married"
    dep_probs[m_married & (age > 50)] = np.array([0.30, 0.38, 0.23, 0.075, 0.012, 0.003])
    dep_probs[m_married & (age <= 50)] = np.array([0.12, 0.34, 0.375, 0.13, 0.029, 0.006])
    dep_probs[m_married & (age < 28)] = np.array([0.45, 0.45, 0.095, 0.005, 0.00, 0.00])
    num_dependents = sample_categorical_matrix(rng, dep_probs, dep_labels)

    # Employment type conditioned on education and age
    emp_labels = np.array(
        ["Salaried_Private", "Salaried_State", "Self_Employed", "Freelance_Gig", "Business_Owner"],
        dtype=object,
    )
    emp_probs = np.tile(np.array([0.34, 0.05, 0.33, 0.24, 0.04]), (n, 1))
    emp_probs[education == "College"] = np.array([0.46, 0.10, 0.24, 0.14, 0.06])
    emp_probs[education == "Bachelor"] = np.array([0.54, 0.16, 0.14, 0.07, 0.09])
    emp_probs[education == "Postgraduate"] = np.array([0.46, 0.24, 0.12, 0.04, 0.14])
    young = age < 26
    emp_probs[young, 4] *= 0.25
    emp_probs[young, 3] *= 1.35
    emp_probs[young] /= emp_probs[young].sum(axis=1, keepdims=True)
    employment_type = sample_categorical_matrix(rng, emp_probs, emp_labels)

    # Occupation sector (weak/moderate predictor with 2 small-sample rare sectors)
    sec_labels = np.array([
        "Manufacturing", "Retail_Trade", "IT_Tech", "Finance_Banking",
        "Healthcare_Edu", "Logistics_Transport", "Construction_RE",
        "Hospitality_Tourism", "Agriculture_Fishery", "Arts_Media",
    ], dtype=object)
    sec_probs = np.tile(
        np.array([0.19, 0.18, 0.12, 0.09, 0.13, 0.10, 0.095, 0.080, 0.009, 0.006]),
        (n, 1),
    )
    # Logically link sector to employment_type
    sec_probs[employment_type == "Salaried_State"] = np.array(
        [0.08, 0.04, 0.08, 0.16, 0.44, 0.09, 0.06, 0.035, 0.010, 0.005]
    )
    sec_probs[employment_type == "Freelance_Gig"] = np.array(
        [0.08, 0.24, 0.14, 0.03, 0.04, 0.22, 0.09, 0.12, 0.015, 0.025]
    )
    occupation_sector = sample_categorical_matrix(rng, sec_probs, sec_labels)

    # Weak / near-noise customer-level variables (realistic for IV screening)
    preferred_contact_channel = rng.choice(
        np.array(["App_Push", "SMS", "Email", "Phone_Call"], dtype=object),
        size=n,
        p=[0.42, 0.30, 0.18, 0.10],
    )

    app_chan_labels = np.array(["Mobile_App", "Branch", "Sales_Agent", "Partner_POS", "Website"], dtype=object)
    app_chan_probs = np.tile(np.array([0.36, 0.24, 0.18, 0.12, 0.10]), (n, 1))
    app_chan_probs[age >= 45] = np.array([0.22, 0.40, 0.18, 0.10, 0.10])
    application_channel = sample_categorical_matrix(rng, app_chan_probs, app_chan_labels)

    # Employment tenure logically bounded by career start age
    career_start_age = np.where(
        education == "Postgraduate", 24,
        np.where(education == "Bachelor", 22, np.where(education == "College", 20, 18))
    )
    max_career_months = np.maximum((age - career_start_age) * 12, 6)
    tenure_share = rng.beta(a=2.0, b=3.2, size=n)
    emp_mult = np.where(
        employment_type == "Salaried_State", 1.35,
        np.where(employment_type == "Freelance_Gig", 0.55,
                 np.where(employment_type == "Business_Owner", 1.15, 1.0))
    )
    employment_tenure_months = np.clip(
        np.round(max_career_months * tenure_share * emp_mult),
        3,
        max_career_months,
    ).astype(int)

    # Monthly income (VND)
    region_income_mult = np.select(
        [region == "HCMC", region == "Hanoi", region == "Da_Nang",
         region == "Tier2_South", region == "Tier2_North"],
        [1.28, 1.24, 1.05, 0.92, 0.90],
        default=0.84,
    )
    edu_income_mult = np.select(
        [education == "Postgraduate", education == "Bachelor", education == "College"],
        [1.45, 1.18, 0.96],
        default=0.78,
    )
    emp_income_mult = np.select(
        [employment_type == "Business_Owner", employment_type == "Salaried_Private",
         employment_type == "Self_Employed", employment_type == "Salaried_State"],
        [1.65, 1.08, 1.02, 0.94],
        default=0.80,
    )
    age_income_mult = 0.72 + 0.025 * np.minimum(age - 20, 25) - 0.005 * np.maximum(age - 45, 0)
    tenure_income_mult = 1.0 + 0.0025 * np.minimum(employment_tenure_months, 120)
    income_sigma = np.where(
        np.isin(employment_type, ["Business_Owner", "Self_Employed", "Freelance_Gig"]), 0.42, 0.28
    )
    log_income = (
        np.log(13.5)
        + np.log(region_income_mult * edu_income_mult * emp_income_mult * age_income_mult * tenure_income_mult)
        + rng.normal(0.0, income_sigma, size=n)
    )
    monthly_income_vnd = np.clip(
        np.round(np.exp(log_income) * 1_000_000 / 100_000) * 100_000,
        5_500_000,
        180_000_000,
    ).astype(np.int64)

    # Housing status conditioned on age and income rank
    house_labels = np.array(["Own_Outright", "Mortgage", "Rent", "Living_With_Family"], dtype=object)
    house_probs = np.tile(np.array([0.58, 0.18, 0.12, 0.12]), (n, 1))
    house_probs[age < 50] = np.array([0.38, 0.32, 0.18, 0.12])
    house_probs[age < 38] = np.array([0.16, 0.30, 0.34, 0.20])
    house_probs[age < 27] = np.array([0.04, 0.08, 0.48, 0.40])
    inc_rank = pd.Series(monthly_income_vnd).rank(pct=True).to_numpy()
    house_probs[inc_rank > 0.70] *= np.array([1.45, 1.45, 0.55, 0.65])
    house_probs[inc_rank < 0.30] *= np.array([0.50, 0.55, 1.45, 1.35])
    house_probs /= house_probs.sum(axis=1, keepdims=True)
    housing_status = sample_categorical_matrix(rng, house_probs, house_labels)

    # Bank relationship tenure bounded by (age - 18) * 12
    max_bank_months = np.maximum((age - 18) * 12, 6)
    bank_tenure_months = np.clip(
        np.round(rng.gamma(shape=2.4, scale=18.0, size=n)) + 6,
        6,
        np.minimum(max_bank_months, 180),
    ).astype(int)

    # Weak cross-sell depth variable (1..5 products held with bank)
    prod_cnt_lambda = 0.65 + 0.012 * np.minimum(bank_tenure_months, 96) + 0.25 * (inc_rank > 0.65)
    num_bank_products = np.clip(1 + rng.poisson(prod_cnt_lambda), 1, 5).astype(int)

    # Primary product held with our bank
    u_prod = rng.random(n)
    u_cc = rng.random(n)
    is_metro = np.isin(region, ["HCMC", "Hanoi", "Da_Nang"])
    cc_prob = np.where(is_metro, 0.60, 0.45)
    product_type = np.where(u_cc < cc_prob, "Credit_Card", "Unsecured_Loan").astype(object)
    auto_mask = (monthly_income_vnd >= 22_000_000) & (u_prod < 0.18)
    product_type[auto_mask] = "Auto_Loan"
    mort_mask = (housing_status == "Mortgage") & (monthly_income_vnd >= 18_000_000) & (rng.random(n) < 0.52)
    product_type[mort_mask] = "Mortgage_Loan"

    # Existing credit limit at our bank
    limit_mult = np.where(
        product_type == "Credit_Card", rng.uniform(1.8, 4.8, size=n),
        np.where(
            product_type == "Unsecured_Loan", rng.uniform(3.0, 9.5, size=n),
            np.where(
                product_type == "Auto_Loan", rng.uniform(12.0, 26.0, size=n),
                rng.uniform(28.0, 65.0, size=n),
            ),
        ),
    )
    existing_credit_limit_vnd = np.maximum(
        (np.round((monthly_income_vnd * limit_mult) / 1_000_000) * 1_000_000).astype(np.int64),
        10_000_000,
    )

    # Latent financial stress factor (moderated correlation so portfolio feels post-approval realistic)
    dep_to_income = num_dependents / (monthly_income_vnd / 10_000_000.0)
    emp_risk = np.select(
        [employment_type == "Freelance_Gig", employment_type == "Self_Employed",
         employment_type == "Business_Owner", employment_type == "Salaried_Private"],
        [0.42, 0.20, 0.10, -0.06],
        default=-0.30,
    )
    housing_risk = np.select(
        [housing_status == "Rent", housing_status == "Living_With_Family",
         housing_status == "Mortgage"],
        [0.24, 0.08, -0.08],
        default=-0.28,
    )
    product_risk = np.select(
        [product_type == "Unsecured_Loan", product_type == "Credit_Card",
         product_type == "Auto_Loan"],
        [0.22, 0.08, -0.18],
        default=-0.35,
    )
    edu_risk = np.select(
        [education == "High_School", education == "College", education == "Bachelor"],
        [0.20, 0.06, -0.06],
        default=-0.18,
    )
    # J-shaped senior age pressure (mild pre-retirement income squeeze at age >= 58)
    age_stress = -0.018 * (age - 35.0) + 0.055 * np.maximum(age - 55, 0)
    macro_drift = np.where(cohort_idx >= 9, 0.10, 0.0)

    latent_stress = (
        age_stress
        - 0.004 * np.minimum(employment_tenure_months, 96)
        - 0.003 * np.minimum(bank_tenure_months, 84)
        - 0.18 * np.log(monthly_income_vnd / 20_000_000.0)
        + 0.18 * np.minimum(dep_to_income, 2.5)
        + emp_risk
        + housing_risk
        + product_risk
        + edu_risk
        + macro_drift
        + rng.normal(0.0, 1.10, size=n)
    )
    latent_stress = (latent_stress - latent_stress.mean()) / latent_stress.std()

    # Assign population membership across the 3 tables (Union = 100,000)
    perm = rng.permutation(n)
    in_customer_info = np.zeros(n, dtype=bool)
    force_cic_only = np.zeros(n, dtype=bool)
    force_txn_only = np.zeros(n, dtype=bool)
    force_cic_txn_only = np.zeros(n, dtype=bool)

    c1 = N_BOOKED_MASTER
    c2 = c1 + N_CIC_ONLY
    c3 = c2 + N_TXN_ONLY
    in_customer_info[perm[:c1]] = True
    force_cic_only[perm[c1:c2]] = True
    force_txn_only[perm[c2:c3]] = True
    force_cic_txn_only[perm[c3:]] = True

    df_cust_all = pd.DataFrame({
        "customer_id": customer_ids,
        "snapshot_date": snapshot_dates.strftime("%Y-%m-%d"),
        "age": age,
        "gender": gender,
        "marital_status": marital_status,
        "num_dependents": num_dependents,
        "education_level": education,
        "region": region,
        "housing_status": housing_status,
        "employment_type": employment_type,
        "occupation_sector": occupation_sector,
        "employment_tenure_months": employment_tenure_months,
        "monthly_income_vnd": monthly_income_vnd,
        "bank_tenure_months": bank_tenure_months,
        "num_bank_products": num_bank_products,
        "application_channel": application_channel,
        "preferred_contact_channel": preferred_contact_channel,
        "product_type": product_type,
        "existing_credit_limit_vnd": existing_credit_limit_vnd,
    })

    internals = {
        "customer_id": customer_ids,
        "snapshot_date": snapshot_dates.to_numpy(),
        "cohort_idx": cohort_idx,
        "age": age,
        "education": education,
        "region": region,
        "num_dependents": num_dependents,
        "housing_status": housing_status,
        "employment_type": employment_type,
        "occupation_sector": occupation_sector,
        "employment_tenure_months": employment_tenure_months,
        "monthly_income_vnd": monthly_income_vnd,
        "bank_tenure_months": bank_tenure_months,
        "num_bank_products": num_bank_products,
        "application_channel": application_channel,
        "product_type": product_type,
        "existing_credit_limit_vnd": existing_credit_limit_vnd,
        "latent_stress": latent_stress,
        "in_customer_info": in_customer_info,
        "force_cic_only": force_cic_only,
        "force_txn_only": force_txn_only,
        "force_cic_txn_only": force_cic_txn_only,
    }
    return df_cust_all, internals


def generate_cic_bureau(
    rng: np.random.Generator, internals: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Generate Vietnam CIC credit bureau snapshot with realistic bias, weak vars, nulls, and quirks."""
    n = len(internals["customer_id"])
    age = internals["age"]
    bank_tenure = internals["bank_tenure_months"]
    income = internals["monthly_income_vnd"]
    region = internals["region"]
    product = internals["product_type"]
    internal_limit = internals["existing_credit_limit_vnd"]
    stress = internals["latent_stress"]
    snapshot_dates = pd.to_datetime(internals["snapshot_date"])

    # CIC hit mask (~94% booked hit; 6% thin-file/NTC)
    no_hit_logit = (
        -3.1
        + 1.35 * (age < 26).astype(float)
        + 0.95 * (bank_tenure < 15).astype(float)
        - 1.80 * np.isin(product, ["Mortgage_Loan", "Auto_Loan"]).astype(float)
    )
    cic_hit = rng.random(n) >= sigmoid(no_hit_logit)
    cic_hit[internals["force_cic_only"] | internals["force_cic_txn_only"]] = True
    cic_hit[internals["force_txn_only"]] = False

    report_lag_days = rng.integers(0, 15, size=n)
    cic_report_dt = snapshot_dates - pd.to_timedelta(report_lag_days, unit="D")

    max_credit_age = np.maximum((age - 18) * 12, bank_tenure)
    extra_history = np.round(rng.gamma(shape=1.6, scale=16.0, size=n)).astype(int)
    months_since_oldest = np.clip(bank_tenure + extra_history, bank_tenure, max_credit_age).astype(int)

    # Active loans & credit cards
    is_internal_loan = np.isin(product, ["Unsecured_Loan", "Auto_Loan", "Mortgage_Loan"]).astype(int)
    extra_loans_lambda = np.clip(0.35 + 0.25 * np.maximum(stress, -0.5) + 0.015 * (age - 25), 0.1, 3.0)
    num_active_loans = is_internal_loan + np.minimum(rng.poisson(extra_loans_lambda), 5)

    is_internal_cc = (product == "Credit_Card").astype(int)
    cc_lambda = np.where(np.isin(region, ["HCMC", "Hanoi", "Da_Nang"]), 1.05, 0.58) * (
        0.72 + 0.40 * np.clip(income / 25_000_000.0, 0.3, 2.5)
    )
    num_credit_cards = is_internal_cc + np.minimum(rng.poisson(cc_lambda), 5)

    total_facilities = np.maximum(num_active_loans + num_credit_cards, 1)
    inst_frac = np.clip(0.55 + 0.10 * stress + rng.normal(0, 0.16, size=n), 0.25, 1.0)
    num_institutions = np.clip(
        np.round(1 + (total_facilities - 1) * inst_frac), 1, np.minimum(total_facilities, 7)
    ).astype(int)

    # Weak CIC variables: closed accounts in past 36m & third-party guarantee flag
    closed_lambda = np.clip(0.35 + 0.015 * np.minimum(months_since_oldest, 120), 0.2, 2.5)
    cic_num_closed_accounts_36m = np.minimum(rng.poisson(closed_lambda), 8).astype(int)
    cic_guarantee_flag = (rng.random(n) < np.where(age >= 30, 0.052, 0.022)).astype(int)

    # Card limits & balances
    other_cc_limit = np.where(
        num_credit_cards > is_internal_cc,
        (num_credit_cards - is_internal_cc) * income * rng.uniform(1.5, 3.5, size=n),
        0.0,
    )
    internal_cc_limit = np.where(is_internal_cc == 1, internal_limit, 0.0)
    cic_card_limit_vnd = (np.round((internal_cc_limit + other_cc_limit) / 1_000_000) * 1_000_000).astype(np.int64)

    util_logit = -0.60 + 0.85 * stress + rng.normal(0.0, 0.72, size=n)
    card_util = np.where(cic_card_limit_vnd > 0, np.clip(sigmoid(util_logit), 0.01, 0.99), 0.0)
    cic_card_balance_vnd = (np.round((cic_card_limit_vnd * card_util) / 100_000) * 100_000).astype(np.int64)

    # Total limits & outstanding debt
    other_loan_limit = np.where(
        num_active_loans > is_internal_loan,
        (num_active_loans - is_internal_loan) * income * rng.uniform(2.5, 8.0, size=n),
        0.0,
    )
    internal_loan_limit = np.where(is_internal_loan == 1, internal_limit, 0.0)
    cic_total_credit_limit_vnd = np.maximum(
        (np.round((internal_loan_limit + other_loan_limit + cic_card_limit_vnd) / 1_000_000) * 1_000_000).astype(np.int64),
        internal_limit,
    )

    loan_limit_total = np.maximum(cic_total_credit_limit_vnd - cic_card_limit_vnd, 0)
    loan_bal_ratio = np.clip(0.55 + 0.11 * stress + rng.normal(0.0, 0.19, size=n), 0.08, 0.98)
    loan_balance_vnd = (np.round((loan_limit_total * loan_bal_ratio) / 100_000) * 100_000).astype(np.int64)

    cic_total_outstanding_debt_vnd = loan_balance_vnd + cic_card_balance_vnd
    cic_credit_utilization_ratio = np.round(
        np.divide(
            cic_total_outstanding_debt_vnd,
            cic_total_credit_limit_vnd,
            out=np.zeros(n, dtype=float),
            where=cic_total_credit_limit_vnd > 0,
        ),
        4,
    )

    loan_monthly_factor = np.where(
        product == "Mortgage_Loan", 0.011,
        np.where(product == "Auto_Loan", 0.022, 0.036)
    )
    cic_monthly_debt_obligation_vnd = (
        np.round((loan_balance_vnd * loan_monthly_factor + cic_card_balance_vnd * 0.05) / 100_000) * 100_000
    ).astype(np.int64)

    # Hard inquiries with REALISTIC RATE-SHOPPING SELECTION BIAS:
    # Prime Mortgage/Auto borrowers often shop 4-6 banks simultaneously, generating high 3m
    # inquiries despite low default risk -> causes non-monotonic dip/flattening at 4-6 inquiries!
    inq_3m_lambda = np.clip(np.exp(-0.55 + 0.55 * stress), 0.05, 5.0)
    num_inquiries_3m = np.minimum(rng.poisson(inq_3m_lambda), 10)
    prime_shopper = (
        np.isin(product, ["Mortgage_Loan", "Auto_Loan"])
        & (stress < 0.0)
        & (rng.random(n) < 0.22)
    )
    num_inquiries_3m = np.where(
        prime_shopper,
        np.maximum(num_inquiries_3m, rng.choice([4, 5, 6], size=n, p=[0.42, 0.38, 0.20])),
        num_inquiries_3m,
    )
    num_inquiries_12m = num_inquiries_3m + np.minimum(rng.poisson(inq_3m_lambda * 1.45), 14)

    # Debt groups (1=Standard, 2=Special Mention, 3-5=NPL)
    p_grp2_plus = sigmoid(-2.55 + 1.05 * stress + rng.normal(0, 0.55, size=n))
    p_grp3_plus = sigmoid(-4.35 + 1.15 * stress + rng.normal(0, 0.55, size=n))
    u_curr = rng.random(n)
    debt_group_current = np.ones(n, dtype=int)
    debt_group_current = np.where(u_curr < p_grp2_plus, 2, debt_group_current)
    debt_group_current = np.where(
        u_curr < p_grp3_plus,
        rng.choice([3, 4, 5], size=n, p=[0.62, 0.25, 0.13]),
        debt_group_current,
    )
    rej_bump = internals["force_cic_only"] & (debt_group_current == 1) & (rng.random(n) < 0.22)
    debt_group_current = np.where(rej_bump, rng.choice([2, 3], size=n, p=[0.72, 0.28]), debt_group_current)

    debt_group_12m = debt_group_current.copy()
    bump12 = (debt_group_12m == 1) & (rng.random(n) < sigmoid(-2.30 + 0.90 * stress))
    debt_group_12m = np.where(bump12, rng.choice([2, 3], size=n, p=[0.84, 0.16]), debt_group_12m)
    bump12_from2 = (debt_group_12m == 2) & (rng.random(n) < sigmoid(-2.6 + 0.75 * stress))
    debt_group_12m = np.where(bump12_from2, 3, debt_group_12m)
    debt_group_12m = np.maximum(debt_group_12m, debt_group_current)

    debt_group_36m = debt_group_12m.copy()
    bump36 = (debt_group_36m == 1) & (rng.random(n) < sigmoid(-2.10 + 0.75 * stress))
    debt_group_36m = np.where(bump36, rng.choice([2, 3, 4], size=n, p=[0.74, 0.20, 0.06]), debt_group_36m)
    bump36_from2 = (debt_group_36m == 2) & (rng.random(n) < sigmoid(-2.2 + 0.70 * stress))
    debt_group_36m = np.where(bump36_from2, rng.choice([3, 4], size=n, p=[0.78, 0.22]), debt_group_36m)
    debt_group_36m = np.maximum(debt_group_36m, debt_group_12m)

    num_dpd30_12m = np.zeros(n, dtype=int)
    mask_g2 = debt_group_12m == 2
    mask_g3p = debt_group_12m >= 3
    num_dpd30_12m[mask_g2] = np.clip(rng.poisson(1.3, size=mask_g2.sum()) + 1, 1, 6)
    num_dpd30_12m[mask_g3p] = np.clip(rng.poisson(2.6, size=mask_g3p.sum()) + 2, 2, 10)
    has_npl_36m = (debt_group_36m >= 3).astype(int)

    dti_cic = np.clip(cic_monthly_debt_obligation_vnd / income, 0.0, 2.0)
    raw_cic_score = (
        730.0
        - 62.0 * (debt_group_current - 1)
        - 34.0 * (debt_group_12m - debt_group_current)
        - 20.0 * has_npl_36m
        - 88.0 * cic_credit_utilization_ratio
        - 12.0 * num_inquiries_3m
        - 38.0 * np.minimum(dti_cic, 1.2)
        - 14.0 * num_dpd30_12m
        + 0.42 * np.minimum(months_since_oldest, 120)
        + rng.normal(0.0, 38.0, size=n)
    )
    cic_score = np.clip(np.round(raw_cic_score), 350, 850).astype(int)

    cic_signals = {
        "cic_hit": cic_hit,
        "cic_score": np.where(cic_hit, cic_score, np.nan),
        "debt_group_current": np.where(cic_hit, debt_group_current, 0),
        "debt_group_12m": np.where(cic_hit, debt_group_12m, 0),
        "num_credit_cards": np.where(cic_hit, num_credit_cards, -1),
        "cic_util": np.where(cic_hit, cic_credit_utilization_ratio, np.nan),
        "dti_cic": np.where(cic_hit, dti_cic, np.nan),
        "num_inquiries_3m": np.where(cic_hit, num_inquiries_3m, np.nan),
        "prime_shopper": prime_shopper,
        "num_dpd30_12m": np.where(cic_hit, num_dpd30_12m, np.nan),
        "num_closed_36m": np.where(cic_hit, cic_num_closed_accounts_36m, np.nan),
        "guarantee_flag": np.where(cic_hit, cic_guarantee_flag, 0),
    }

    df_cic = pd.DataFrame({
        "customer_id": internals["customer_id"],
        "cic_report_date": cic_report_dt.strftime("%Y-%m-%d"),
        "cic_score": cic_score.astype(float),
        "cic_debt_group_current": debt_group_current,
        "cic_worst_debt_group_12m": debt_group_12m,
        "cic_worst_debt_group_36m": debt_group_36m,
        "cic_num_active_loans": num_active_loans,
        "cic_num_credit_cards": num_credit_cards,
        "cic_num_credit_institutions": num_institutions,
        "cic_num_closed_accounts_36m": cic_num_closed_accounts_36m,
        "cic_guarantee_flag": cic_guarantee_flag,
        "cic_card_limit_vnd": cic_card_limit_vnd.astype(float),
        "cic_card_balance_vnd": cic_card_balance_vnd.astype(float),
        "cic_total_credit_limit_vnd": cic_total_credit_limit_vnd.astype(float),
        "cic_total_outstanding_debt_vnd": cic_total_outstanding_debt_vnd.astype(float),
        "cic_credit_utilization_ratio": cic_credit_utilization_ratio,
        "cic_monthly_debt_obligation_vnd": cic_monthly_debt_obligation_vnd.astype(float),
        "cic_num_inquiries_3m": num_inquiries_3m,
        "cic_num_inquiries_12m": num_inquiries_12m,
        "cic_months_since_oldest_account": months_since_oldest.astype(float),
        "cic_num_dpd30_last_12m": num_dpd30_12m,
        "cic_has_npl_history_36m": has_npl_36m,
    }).loc[cic_hit].reset_index(drop=True)

    m = len(df_cic)

    # Appropriate nulls
    no_card = df_cic["cic_num_credit_cards"] == 0
    df_cic.loc[no_card, ["cic_card_limit_vnd", "cic_card_balance_vnd"]] = np.nan
    unscorable = (rng.random(m) < 0.022) | ((df_cic["cic_months_since_oldest_account"] <= 9) & (rng.random(m) < 0.12))
    df_cic.loc[unscorable, "cic_score"] = np.nan
    df_cic.loc[rng.random(m) < 0.015, "cic_months_since_oldest_account"] = np.nan
    df_cic.loc[rng.random(m) < 0.020, "cic_monthly_debt_obligation_vnd"] = np.nan

    # Mild inconsistencies
    overlimit_mask = (df_cic["cic_credit_utilization_ratio"] > 0.85) & (rng.random(m) < 0.08)
    if overlimit_mask.any():
        bump = rng.uniform(1.01, 1.22, size=overlimit_mask.sum())
        df_cic.loc[overlimit_mask, "cic_credit_utilization_ratio"] = np.round(bump, 4)
        df_cic.loc[overlimit_mask, "cic_total_outstanding_debt_vnd"] = np.round(
            df_cic.loc[overlimit_mask, "cic_total_credit_limit_vnd"] * bump / 100_000
        ) * 100_000

    lag_mask = rng.random(m) < 0.008
    if lag_mask.any():
        shrink = rng.uniform(0.65, 0.90, size=lag_mask.sum())
        df_cic.loc[lag_mask, "cic_total_credit_limit_vnd"] = np.maximum(
            np.round(df_cic.loc[lag_mask, "cic_total_credit_limit_vnd"] * shrink / 1_000_000) * 1_000_000,
            5_000_000,
        )

    late_pull = rng.random(m) < 0.003
    if late_pull.any():
        hit_snap = pd.to_datetime(internals["snapshot_date"][cic_hit])[late_pull]
        late_dt = hit_snap + pd.to_timedelta(rng.integers(1, 4, size=late_pull.sum()), unit="D")
        df_cic.loc[late_pull, "cic_report_date"] = late_dt.strftime("%Y-%m-%d")

    # Duplicate earlier CIC pulls (~0.3%)
    dup_idx = rng.choice(m, size=int(m * 0.003), replace=False)
    df_dup = df_cic.iloc[dup_idx].copy()
    earlier_days = rng.integers(15, 46, size=len(df_dup))
    df_dup["cic_report_date"] = (
        pd.to_datetime(df_dup["cic_report_date"]) - pd.to_timedelta(earlier_days, unit="D")
    ).dt.strftime("%Y-%m-%d")
    valid_sc = df_dup["cic_score"].notna()
    df_dup.loc[valid_sc, "cic_score"] = np.clip(
        df_dup.loc[valid_sc, "cic_score"] + rng.integers(-18, 19, size=valid_sc.sum()),
        350,
        850,
    )
    df_cic = pd.concat([df_cic, df_dup], ignore_index=True)
    df_cic = df_cic.sample(frac=1.0, random_state=SEED + 1).reset_index(drop=True)

    return df_cic, cic_signals


def generate_transaction_history_vectorized(
    rng: np.random.Generator,
    internals: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fully vectorized 6-month pre-snapshot transaction ledger (~2.78M rows for 100k customers)."""
    n = len(internals["customer_id"])
    customer_ids = internals["customer_id"]
    snapshot_dates = pd.to_datetime(internals["snapshot_date"])
    income = internals["monthly_income_vnd"].astype(float)
    emp_type = internals["employment_type"]
    dependents = internals["num_dependents"]
    region = internals["region"]
    internal_limit = internals["existing_credit_limit_vnd"].astype(float)
    product = internals["product_type"]
    stress = internals["latent_stress"]

    is_active = rng.random(n) >= 0.04
    is_active[internals["force_txn_only"] | internals["force_cic_txn_only"]] = True
    is_active[internals["force_cic_only"]] = False

    salaried = np.isin(emp_type, ["Salaried_Private", "Salaried_State"])
    has_internal_loan_repay = is_active & (~internals["force_txn_only"])

    salary_discrepancy_mult = np.ones(n, dtype=float)
    disc_mask = rng.random(n) < 0.015
    salary_discrepancy_mult[disc_mask] = rng.choice([0.62, 0.72, 1.38, 1.55], size=disc_mask.sum())

    internal_pay_factor = np.where(
        product == "Mortgage_Loan", 0.010,
        np.where(product == "Auto_Loan", 0.020,
                 np.where(product == "Unsecured_Loan", 0.032, 0.045))
    )
    internal_monthly_payment = np.maximum(
        np.round((internal_limit * internal_pay_factor * rng.uniform(0.65, 1.10, size=n)) / 100_000) * 100_000,
        500_000.0,
    )

    region_cost = np.where(np.isin(region, ["HCMC", "Hanoi"]), 1.12, 0.94)
    dep_cost = 1.0 + 0.08 * dependents

    bal_months_of_income = np.clip(
        np.exp(0.25 - 0.50 * stress + rng.normal(0.0, 0.68, size=n)),
        0.05,
        8.0,
    )
    bal = np.round((income * bal_months_of_income) / 100_000) * 100_000

    chunks_cid: list[np.ndarray] = []
    chunks_days: list[np.ndarray] = []
    chunks_type: list[np.ndarray] = []
    chunks_dir: list[np.ndarray] = []
    chunks_chan: list[np.ndarray] = []
    chunks_amt: list[np.ndarray] = []
    chunks_stat: list[np.ndarray] = []
    chunks_bal: list[np.ndarray] = []

    agg_inflow_6m = np.zeros(n, dtype=float)
    agg_outflow_6m = np.zeros(n, dtype=float)
    agg_cash_adv_6m = np.zeros(n, dtype=float)
    agg_high_risk_6m = np.zeros(n, dtype=float)
    agg_nsf_cnt = np.zeros(n, dtype=int)
    agg_late_fee_cnt = np.zeros(n, dtype=int)
    agg_salary_months = np.zeros(n, dtype=int)
    agg_txn_cnt = np.zeros(n, dtype=int)

    bal_sum_early = np.zeros(n, dtype=float)
    bal_cnt_early = np.zeros(n, dtype=int)
    bal_sum_late = np.zeros(n, dtype=float)
    bal_cnt_late = np.zeros(n, dtype=int)
    bal_min = np.full(n, np.inf, dtype=float)

    idx_all = np.arange(n, dtype=np.int32)

    def record_events(
        mask: np.ndarray,
        days_before: np.ndarray,
        t_type: str | np.ndarray,
        direction: str,
        channel: str | np.ndarray,
        amount: np.ndarray,
        status: str | np.ndarray,
        bal_after: np.ndarray,
        is_early: bool,
    ) -> None:
        if not mask.any():
            return
        k = int(mask.sum())
        c_sub = idx_all[mask]
        d_sub = days_before[mask].astype(np.int32)
        a_sub = amount[mask].astype(np.int64)
        b_sub = (np.round(bal_after[mask] / 10_000) * 10_000).astype(np.int64)

        chunks_cid.append(c_sub)
        chunks_days.append(d_sub)
        chunks_type.append(np.full(k, t_type, dtype=object) if isinstance(t_type, str) else t_type[mask])
        chunks_dir.append(np.full(k, direction, dtype=object))
        chunks_chan.append(np.full(k, channel, dtype=object) if isinstance(channel, str) else channel[mask])
        chunks_amt.append(a_sub)
        chunks_stat.append(np.full(k, status, dtype=object) if isinstance(status, str) else status[mask])
        chunks_bal.append(b_sub)

        agg_txn_cnt[mask] += 1
        bal_min[mask] = np.minimum(bal_min[mask], b_sub)
        if is_early:
            bal_sum_early[mask] += b_sub
            bal_cnt_early[mask] += 1
        else:
            bal_sum_late[mask] += b_sub
            bal_cnt_late[mask] += 1

    for m in range(5, -1, -1):
        m_start = (m + 1) * 30
        is_early = m >= 3
        recent_pressure = np.maximum(stress, 0.0) * (0.22 if m < 3 else 0.0)
        eff_stress = stress + recent_pressure

        # 1) Primary Monthly Inflow
        miss_sal_prob = sigmoid(-3.5 + 0.90 * eff_stress)
        sal_mask = is_active & salaried & (rng.random(n) >= miss_sal_prob)
        sal_days = m_start - rng.integers(1, 7, size=n)
        sal_amt = np.maximum(
            np.round((income * salary_discrepancy_mult * rng.uniform(0.94, 1.07, size=n)) / 10_000) * 10_000,
            1_000_000.0,
        )
        bal[sal_mask] += sal_amt[sal_mask]
        agg_inflow_6m[sal_mask] += sal_amt[sal_mask]
        agg_salary_months[sal_mask] += 1
        record_events(sal_mask, sal_days, "SALARY_CREDIT", "CREDIT", "AUTO_DEBIT", sal_amt, "SUCCESS", bal, is_early)

        nonsal_mask = is_active & (~salaried)
        in_scale = np.maximum(0.55, 1.0 - 0.08 * recent_pressure)
        w1 = rng.uniform(0.45, 0.75, size=n)
        ns_days1 = m_start - rng.integers(2, 10, size=n)
        ns_amt1 = np.maximum(
            np.round((income * in_scale * rng.uniform(0.80, 1.22, size=n) * w1) / 10_000) * 10_000,
            300_000.0,
        )
        ns_chan1 = np.where(rng.random(n) < 0.78, "MOBILE_APP", "BRANCH").astype(object)
        bal[nonsal_mask] += ns_amt1[nonsal_mask]
        agg_inflow_6m[nonsal_mask] += ns_amt1[nonsal_mask]
        record_events(nonsal_mask, ns_days1, "TRANSFER_IN", "CREDIT", ns_chan1, ns_amt1, "SUCCESS", bal, is_early)

        # 2) Scheduled Loan / Card Repayment
        rep_mask = has_internal_loan_repay
        rep_days = m_start - rng.integers(10, 17, size=n)
        rep_amt = np.maximum(
            np.round((internal_monthly_payment * rng.uniform(0.95, 1.05, size=n)) / 10_000) * 10_000,
            300_000.0,
        )
        rep_chan = np.where(rng.random(n) < 0.72, "AUTO_DEBIT", "MOBILE_APP").astype(object)
        rep_fail = rep_mask & (bal < rep_amt) & (rng.random(n) < 0.65)
        rep_succ = rep_mask & (~rep_fail)
        bal[rep_succ] = np.maximum(0.0, bal[rep_succ] - rep_amt[rep_succ])
        agg_outflow_6m[rep_succ] += rep_amt[rep_succ]
        agg_nsf_cnt[rep_fail] += 1
        rep_status = np.where(rep_fail, "FAILED_NSF", "SUCCESS").astype(object)
        record_events(rep_mask, rep_days, "LOAN_REPAYMENT", "DEBIT", rep_chan, rep_amt, rep_status, bal, is_early)

        if rep_fail.any():
            fee_days = np.maximum(1, rep_days - rng.integers(2, 6, size=n))
            fee_amt = np.full(n, 250_000.0)
            bal[rep_fail] = np.maximum(0.0, bal[rep_fail] - fee_amt[rep_fail])
            agg_outflow_6m[rep_fail] += fee_amt[rep_fail]
            agg_late_fee_cnt[rep_fail] += 1
            record_events(rep_fail, fee_days, "LATE_FEE_CHARGE", "DEBIT", "AUTO_DEBIT", fee_amt, "SUCCESS", bal, is_early)

        # 3) Secondary Inflow
        sec_in_mask = (nonsal_mask & (rng.random(n) < 0.78)) | (is_active & salaried & (rng.random(n) < 0.25))
        sec_days = m_start - rng.integers(14, 22, size=n)
        sec_amt = np.where(
            nonsal_mask,
            np.maximum(np.round((income * in_scale * rng.uniform(0.75, 1.20, size=n) * (1.0 - w1)) / 10_000) * 10_000, 300_000.0),
            np.maximum(np.round((income * rng.uniform(0.06, 0.25, size=n)) / 10_000) * 10_000, 200_000.0),
        )
        is_cash_dep = rng.random(n) < 0.22
        sec_type = np.where(is_cash_dep, "CASH_DEPOSIT", "TRANSFER_IN").astype(object)
        sec_chan = np.where(is_cash_dep, "BRANCH", "MOBILE_APP").astype(object)
        bal[sec_in_mask] += sec_amt[sec_in_mask]
        agg_inflow_6m[sec_in_mask] += sec_amt[sec_in_mask]
        record_events(sec_in_mask, sec_days, sec_type, "CREDIT", sec_chan, sec_amt, "SUCCESS", bal, is_early)

        # 4 & 5) Living Expenses
        spend_ratio = np.clip(
            (0.46 + 0.10 * eff_stress) * region_cost * dep_cost * rng.uniform(0.80, 1.20, size=n),
            0.22,
            0.98,
        )
        exp_split = rng.uniform(0.42, 0.62, size=n)
        exp1_amt = np.maximum(np.round((income * spend_ratio * exp_split) / 10_000) * 10_000, 100_000.0)
        exp1_days = m_start - rng.integers(8, 19, size=n)
        exp1_chan = np.where(rng.random(n) < 0.56, "POS", "ONLINE_ECOM").astype(object)
        bal[is_active] = np.maximum(0.0, bal[is_active] - exp1_amt[is_active])
        agg_outflow_6m[is_active] += exp1_amt[is_active]
        record_events(is_active, exp1_days, "LIVING_EXPENSE", "DEBIT", exp1_chan, exp1_amt, "SUCCESS", bal, is_early)

        exp2_mask = is_active & (rng.random(n) < 0.72)
        exp2_amt = np.maximum(np.round((income * spend_ratio * (1.0 - exp_split)) / 10_000) * 10_000, 100_000.0)
        exp2_days = m_start - rng.integers(19, 29, size=n)
        exp2_chan = np.where(rng.random(n) < 0.52, "POS", "ONLINE_ECOM").astype(object)
        bal[exp2_mask] = np.maximum(0.0, bal[exp2_mask] - exp2_amt[exp2_mask])
        agg_outflow_6m[exp2_mask] += exp2_amt[exp2_mask]
        record_events(exp2_mask, exp2_days, "LIVING_EXPENSE", "DEBIT", exp2_chan, exp2_amt, "SUCCESS", bal, is_early)

        # 6) Outgoing Transfer
        tr_out_mask = is_active & (rng.random(n) < 0.52)
        tr_out_days = m_start - rng.integers(12, 28, size=n)
        tr_out_amt = np.maximum(np.round((income * rng.uniform(0.08, 0.28, size=n)) / 10_000) * 10_000, 200_000.0)
        tr_fail = tr_out_mask & (bal < tr_out_amt) & (rng.random(n) < 0.65)
        tr_succ = tr_out_mask & (~tr_fail)
        bal[tr_succ] = np.maximum(0.0, bal[tr_succ] - tr_out_amt[tr_succ])
        agg_outflow_6m[tr_succ] += tr_out_amt[tr_succ]
        agg_nsf_cnt[tr_fail] += 1
        tr_status = np.where(tr_fail, "FAILED_NSF", "SUCCESS").astype(object)
        record_events(tr_out_mask, tr_out_days, "TRANSFER_OUT", "DEBIT", "MOBILE_APP", tr_out_amt, tr_status, bal, is_early)

        # 7) Cash Advance / ATM Withdrawal
        ca_mask = is_active & (rng.random(n) < sigmoid(-2.45 + 0.85 * eff_stress))
        ca_days = m_start - rng.integers(15, 29, size=n)
        ca_amt = np.maximum(np.round((income * rng.uniform(0.10, 0.35, size=n)) / 100_000) * 100_000, 500_000.0)
        ca_fail = ca_mask & (bal < ca_amt) & (rng.random(n) < 0.60)
        ca_succ = ca_mask & (~ca_fail)
        bal[ca_succ] = np.maximum(0.0, bal[ca_succ] - ca_amt[ca_succ])
        agg_outflow_6m[ca_succ] += ca_amt[ca_succ]
        agg_cash_adv_6m[ca_succ] += ca_amt[ca_succ]
        agg_nsf_cnt[ca_fail] += 1
        ca_status = np.where(ca_fail, "FAILED_NSF", "SUCCESS").astype(object)
        record_events(ca_mask, ca_days, "CASH_ADVANCE_ATM", "DEBIT", "ATM", ca_amt, ca_status, bal, is_early)

        # 8) High-Risk Spend
        hr_mask = is_active & (rng.random(n) < sigmoid(-3.15 + 0.90 * eff_stress))
        hr_days = m_start - rng.integers(15, 29, size=n)
        hr_amt = np.maximum(np.round((income * rng.uniform(0.08, 0.32, size=n)) / 50_000) * 50_000, 300_000.0)
        bal[hr_mask] = np.maximum(0.0, bal[hr_mask] - hr_amt[hr_mask])
        agg_outflow_6m[hr_mask] += hr_amt[hr_mask]
        agg_high_risk_6m[hr_mask] += hr_amt[hr_mask]
        record_events(hr_mask, hr_days, "HIGH_RISK_SPEND", "DEBIT", "ONLINE_ECOM", hr_amt, "SUCCESS", bal, is_early)

    all_cid = np.concatenate(chunks_cid)
    all_days = np.concatenate(chunks_days)
    all_type = np.concatenate(chunks_type)
    all_dir = np.concatenate(chunks_dir)
    all_chan = np.concatenate(chunks_chan)
    all_amt = np.concatenate(chunks_amt)
    all_stat = np.concatenate(chunks_stat)
    all_bal = np.concatenate(chunks_bal).astype(float)

    order = np.lexsort((-all_days, all_cid))
    all_cid = all_cid[order]
    all_days = all_days[order]
    all_type = all_type[order]
    all_dir = all_dir[order]
    all_chan = all_chan[order]
    all_amt = all_amt[order]
    all_stat = all_stat[order]
    all_bal = all_bal[order]

    total_rows = len(all_cid)
    all_snap = snapshot_dates.to_numpy()[all_cid]
    all_txn_dates = (pd.to_datetime(all_snap) - pd.to_timedelta(all_days, unit="D")).strftime("%Y-%m-%d")

    # Weak transaction feature: international / cross-border flag (mostly POS / ONLINE_ECOM)
    intl_eligible = np.isin(all_chan, ["POS", "ONLINE_ECOM"])
    is_international_txn = (intl_eligible & (rng.random(total_rows) < 0.032)).astype(np.int8)

    # Appropriate nulls & mild casing drift
    all_chan = all_chan.copy()
    all_chan[rng.random(total_rows) < 0.015] = None
    all_bal[rng.random(total_rows) < 0.008] = np.nan

    mob_drift = (all_chan == "MOBILE_APP") & (rng.random(total_rows) < 0.025)
    all_chan[mob_drift] = rng.choice(["mobile_app", "MOBILE"], size=mob_drift.sum())
    pos_drift = (all_chan == "POS") & (rng.random(total_rows) < 0.015)
    all_chan[pos_drift] = "pos"

    txn_ids = np.array([f"TXN_{k:08d}" for k in range(1, total_rows + 1)], dtype=object)

    df_txn = pd.DataFrame({
        "txn_id": txn_ids,
        "customer_id": customer_ids[all_cid],
        "txn_date": all_txn_dates,
        "txn_type": all_type,
        "direction": all_dir,
        "channel": all_chan,
        "amount_vnd": all_amt,
        "txn_status": all_stat,
        "balance_after_txn_vnd": all_bal,
        "is_international_txn": is_international_txn,
    })

    # Tiny ETL duplicate transaction ingestion (~0.15%)
    n_dups = int(total_rows * 0.0015)
    dup_rows = df_txn.iloc[rng.choice(total_rows, size=n_dups, replace=False)]
    df_txn = pd.concat([df_txn, dup_rows], ignore_index=True)

    tot_cnt = bal_cnt_early + bal_cnt_late
    avg_bal = np.divide(bal_sum_early + bal_sum_late, tot_cnt, out=np.full(n, np.nan), where=tot_cnt > 0)
    early_bal = np.divide(bal_sum_early, bal_cnt_early, out=avg_bal.copy(), where=bal_cnt_early > 0)
    late_bal = np.divide(bal_sum_late, bal_cnt_late, out=avg_bal.copy(), where=bal_cnt_late > 0)
    bal_min = np.where(tot_cnt > 0, bal_min, np.nan)

    df_txn_agg = pd.DataFrame({
        "customer_id": customer_ids,
        "txn_active": is_active.astype(int),
        "txn_count_6m": agg_txn_cnt,
        "inflow_6m": agg_inflow_6m,
        "outflow_6m": agg_outflow_6m,
        "net_cashflow_ratio": np.divide(
            agg_inflow_6m - agg_outflow_6m,
            agg_inflow_6m,
            out=np.full(n, np.nan),
            where=agg_inflow_6m > 0,
        ),
        "avg_bal_to_income": avg_bal / income,
        "min_bal_to_income": bal_min / income,
        "bal_trend_to_income": (late_bal - early_bal) / income,
        "nsf_cnt_6m": agg_nsf_cnt,
        "late_fee_cnt_6m": agg_late_fee_cnt,
        "cash_adv_ratio": np.divide(agg_cash_adv_6m, agg_outflow_6m, out=np.zeros(n), where=agg_outflow_6m > 0),
        "high_risk_ratio": np.divide(agg_high_risk_6m, agg_outflow_6m, out=np.zeros(n), where=agg_outflow_6m > 0),
        "salary_months_6m": agg_salary_months,
    })
    return df_txn, df_txn_agg


def generate_target(
    rng: np.random.Generator,
    internals: dict[str, np.ndarray],
    cic_signals: dict[str, np.ndarray],
    df_txn_agg: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate realistic 12m default target calibrated to ~7.5% bad rate with:
      - A-Score AUC ~0.68-0.70 (Gini ~0.36-0.40)
      - B-Score AUC ~0.71-0.73 (Gini ~0.42-0.46)
    Includes domain-authentic non-monotonic effects (J-shaped age, U-shaped
    credit card count, rate-shopping inquiry bias, product-mix limit confounding,
    and small-sample tail wobble on dependents & rare occupation sectors).
    """
    n = len(internals["customer_id"])
    age = internals["age"]
    emp_type = internals["employment_type"]
    emp_tenure = internals["employment_tenure_months"]
    housing = internals["housing_status"]
    product = internals["product_type"]
    income = internals["monthly_income_vnd"]
    dependents = internals["num_dependents"]
    cohort_idx = internals["cohort_idx"]
    sector = internals["occupation_sector"]
    app_chan = internals["application_channel"]
    num_bank_prods = internals["num_bank_products"]
    internal_limit = internals["existing_credit_limit_vnd"]

    # 1) Customer Info component (includes weak vars + non-monotonic age, dependents, limit)
    emp_logit = np.select(
        [emp_type == "Freelance_Gig", emp_type == "Self_Employed",
         emp_type == "Business_Owner", emp_type == "Salaried_Private"],
        [0.42, 0.20, 0.06, -0.05],
        default=-0.32,
    )
    housing_logit = np.select(
        [housing == "Rent", housing == "Living_With_Family", housing == "Mortgage"],
        [0.28, 0.10, -0.08],
        default=-0.28,
    )
    product_logit = np.select(
        [product == "Unsecured_Loan", product == "Credit_Card", product == "Auto_Loan"],
        [0.26, 0.08, -0.22],
        default=-0.42,
    )
    # Weak occupation_sector effect + small-sample quirk on rare sectors
    sector_logit = np.select(
        [sector == "Hospitality_Tourism", sector == "Construction_RE", sector == "Logistics_Transport",
         sector == "Retail_Trade", sector == "Finance_Banking", sector == "Healthcare_Edu",
         sector == "IT_Tech", sector == "Agriculture_Fishery", sector == "Arts_Media"],
        [0.18, 0.14, 0.08, 0.04, -0.16, -0.14, -0.12, 0.24, -0.18],
        default=0.0,
    )
    # Weak application channel effect
    chan_logit = np.select(
        [app_chan == "Partner_POS", app_chan == "Sales_Agent", app_chan == "Branch"],
        [0.14, 0.09, -0.10],
        default=0.0,
    )
    # Non-monotonic J-shaped age: drops from 20 to 53, then ticks UP for 57-65 senior tail
    age_logit = -0.022 * (age - 35.0) + 0.095 * np.maximum(age - 54, 0)

    # Non-monotonic num_dependents: rises 0 -> 1 -> 2 -> 3, then dips slightly at 4-5 (extended multi-earner family + low sample)
    dep_logit = np.select(
        [dependents == 0, dependents == 1, dependents == 2, dependents == 3, dependents == 4],
        [-0.08, 0.02, 0.12, 0.24, 0.15],
        default=-0.05,  # dependents == 5 (tiny sample ~0.25%)
    )

    # Non-monotonic existing_credit_limit_vnd via exposure bump in mid-high unsecured tier
    # (10M-25M risky -> 25M-80M lower -> 80M-250M unsecured exposure bump -> >300M prime mortgage)
    limit_bump = np.where(
        (internal_limit >= 90_000_000) & (internal_limit <= 260_000_000) & (product == "Unsecured_Loan"),
        0.35,
        0.0,
    )

    demo_logit = (
        age_logit
        - 0.006 * np.minimum(emp_tenure, 96)
        - 0.18 * np.log(income / 20_000_000.0)
        + dep_logit
        + emp_logit
        + housing_logit
        + product_logit
        + sector_logit
        + chan_logit
        - 0.04 * (num_bank_prods - 2)
        + limit_bump
    )

    # 2) CIC Bureau component (includes U-shaped credit cards & rate-shopping inquiry bias)
    cic_hit = cic_signals["cic_hit"]
    dg_curr = cic_signals["debt_group_current"]
    dg_12m = cic_signals["debt_group_12m"]
    num_cc = cic_signals["num_credit_cards"]
    util = np.nan_to_num(cic_signals["cic_util"], nan=0.45)
    dti = np.nan_to_num(cic_signals["dti_cic"], nan=0.30)
    inq3m = np.nan_to_num(cic_signals["num_inquiries_3m"], nan=1.0)
    prime_shopper = cic_signals["prime_shopper"]
    dpd30 = np.nan_to_num(cic_signals["num_dpd30_12m"], nan=0.0)

    # U-shaped credit card risk: 0 cards slightly elevated, 1-2 prime lowest, 3+ rises
    cc_u_logit = np.select(
        [num_cc == 0, num_cc == 1, num_cc == 2, num_cc == 3, num_cc == 4],
        [0.26, -0.14, -0.12, 0.14, 0.34],
        default=0.65,
    )
    # Inquiries risk: rises with distress inquiries, but prime mortgage/auto rate-shoppers have lower risk
    inq_logit = 0.22 * np.minimum(inq3m, 6.0) - np.where(prime_shopper, 0.95, 0.0)

    cic_logit = np.where(
        cic_hit,
        (
            0.85 * (dg_curr == 2).astype(float)
            + 1.50 * (dg_curr >= 3).astype(float)
            + 0.38 * (dg_12m > dg_curr).astype(float)
            + 1.15 * np.maximum(util - 0.35, 0.0)
            + 0.72 * np.minimum(dti, 1.5)
            + inq_logit
            + 0.22 * np.minimum(dpd30, 5.0)
            + cc_u_logit
        ),
        0.28,
    )

    # 3) Transaction Behavior component (B-Score lift ~+2.5 to +3.5 AUC points over A-Score)
    active = df_txn_agg["txn_active"].to_numpy() == 1
    nsf = df_txn_agg["nsf_cnt_6m"].to_numpy()
    cash_adv = df_txn_agg["cash_adv_ratio"].to_numpy()
    high_risk = df_txn_agg["high_risk_ratio"].to_numpy()
    avg_bal_inc = np.nan_to_num(df_txn_agg["avg_bal_to_income"].to_numpy(), nan=0.5)
    bal_trend = np.nan_to_num(df_txn_agg["bal_trend_to_income"].to_numpy(), nan=0.0)
    net_cf = np.nan_to_num(df_txn_agg["net_cashflow_ratio"].to_numpy(), nan=0.0)
    sal_months = df_txn_agg["salary_months_6m"].to_numpy()
    is_salaried = np.isin(emp_type, ["Salaried_Private", "Salaried_State"])
    missed_salary = np.where(is_salaried & active, np.maximum(6 - sal_months, 0), 0)

    behav_logit = np.where(
        active,
        (
            0.62 * np.minimum(nsf, 5)
            + 1.90 * np.minimum(cash_adv, 0.5)
            + 1.80 * np.minimum(high_risk, 0.4)
            - 0.45 * np.log1p(np.maximum(avg_bal_inc, 0.0))
            - 0.30 * np.clip(bal_trend, -2.5, 2.5)
            - 0.55 * np.clip(net_cf, -1.0, 0.6)
            + 0.36 * np.minimum(missed_salary, 3)
        ),
        0.32,
    )

    oot_drift = np.where(cohort_idx >= 9, 0.14, 0.0)

    # Calibrated for ~7.0% bad rate, A-Score AUC ~0.68-0.70, B-Score AUC ~0.71-0.73
    linear_score = (
        -3.16
        + 0.43 * demo_logit
        + 0.40 * cic_logit
        + 0.62 * behav_logit
        + oot_drift
    )
    noisy_logit = linear_score + rng.normal(0.0, 0.92, size=n)
    pd_true = sigmoid(noisy_logit)
    default_12m = (rng.random(n) < pd_true).astype(int)

    max_dpd_12m = np.zeros(n, dtype=int)
    bad_mask = default_12m == 1
    good_mask = ~bad_mask
    max_dpd_12m[bad_mask] = rng.choice([90, 120, 150, 180], size=bad_mask.sum(), p=[0.32, 0.28, 0.20, 0.20])
    u_good = rng.random(good_mask.sum())
    pd_good = pd_true[good_mask]
    max_dpd_12m[good_mask] = np.where(
        u_good < np.minimum(pd_good * 1.4, 0.35),
        rng.choice([15, 30, 60], size=good_mask.sum(), p=[0.55, 0.30, 0.15]),
        0,
    )
    return default_12m, max_dpd_12m


def inject_customer_nulls_and_inconsistencies(rng: np.random.Generator, df_cust: pd.DataFrame) -> pd.DataFrame:
    """Inject appropriate KYC missingness and mild formatting/entry inconsistencies."""
    df = df_cust.copy()
    n = len(df)

    # Appropriate Missingness
    df.loc[rng.random(n) < 0.045, "education_level"] = np.nan
    df.loc[rng.random(n) < 0.030, "marital_status"] = np.nan
    df.loc[rng.random(n) < 0.025, "housing_status"] = np.nan
    df.loc[rng.random(n) < 0.030, "num_dependents"] = np.nan
    df.loc[rng.random(n) < 0.010, "region"] = np.nan
    df.loc[rng.random(n) < 0.035, "occupation_sector"] = np.nan
    df.loc[rng.random(n) < 0.020, "preferred_contact_channel"] = np.nan

    emp_null_p = np.where(
        np.isin(df["employment_type"].to_numpy(), ["Freelance_Gig", "Self_Employed"]), 0.085, 0.022
    )
    df.loc[rng.random(n) < emp_null_p, "employment_tenure_months"] = np.nan

    inc_null_p = np.where(df["product_type"].to_numpy() == "Credit_Card", 0.030, 0.012)
    df.loc[rng.random(n) < inc_null_p, "monthly_income_vnd"] = np.nan

    # Mild categorical casing / alias drift
    g_m = (df["gender"] == "M") & (rng.random(n) < 0.014)
    g_f = (df["gender"] == "F") & (rng.random(n) < 0.014)
    df.loc[g_m, "gender"] = rng.choice(["Male", "m", "M "], size=g_m.sum())
    df.loc[g_f, "gender"] = rng.choice(["Female", "f", " F"], size=g_f.sum())

    r_hcm = (df["region"] == "HCMC") & (rng.random(n) < 0.020)
    r_hn = (df["region"] == "Hanoi") & (rng.random(n) < 0.020)
    df.loc[r_hcm, "region"] = rng.choice(["HCM", "Ho Chi Minh", "hcmc"], size=r_hcm.sum())
    df.loc[r_hn, "region"] = rng.choice(["Ha Noi", "HN", "hanoi"], size=r_hn.sum())

    e_drift = (df["employment_type"] == "Salaried_Private") & (rng.random(n) < 0.012)
    df.loc[e_drift, "employment_type"] = rng.choice(["salaried_private", "Salaried Private"], size=e_drift.sum())
    e_drift2 = (df["employment_type"] == "Self_Employed") & (rng.random(n) < 0.012)
    df.loc[e_drift2, "employment_type"] = "Self Employed"

    # Rare sentinel / entry glitches
    ten_sent = df["employment_tenure_months"].notna() & (rng.random(n) < 0.0025)
    df.loc[ten_sent, "employment_tenure_months"] = -1

    ten_typo = df["employment_tenure_months"].notna() & (df["employment_tenure_months"] > 0) & (rng.random(n) < 0.0025)
    df.loc[ten_typo, "employment_tenure_months"] = (df.loc[ten_typo, "age"] - 15) * 12 + rng.integers(6, 36, size=ten_typo.sum())

    inc_typo = df["monthly_income_vnd"].notna() & (rng.random(n) < 0.0020)
    if inc_typo.any():
        factors = rng.choice([0.001, 10.0], size=inc_typo.sum(), p=[0.65, 0.35])
        df.loc[inc_typo, "monthly_income_vnd"] = np.round(df.loc[inc_typo, "monthly_income_vnd"] * factors)

    return df


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Generating 100k-scale synthetic scorecard dataset ({N_TOTAL_UNIQUE:,} total unique customers)...")
    df_cust_all, internals = generate_population(rng, N_TOTAL_UNIQUE)
    df_cic, cic_signals = generate_cic_bureau(rng, internals)
    df_txn, df_txn_agg = generate_transaction_history_vectorized(rng, internals)
    default_12m, max_dpd_12m = generate_target(rng, internals, cic_signals, df_txn_agg)

    df_cust_all["max_dpd_12m"] = max_dpd_12m
    df_cust_all["default_12m"] = default_12m

    df_cust = df_cust_all.loc[internals["in_customer_info"]].reset_index(drop=True)
    df_cust = inject_customer_nulls_and_inconsistencies(rng, df_cust)

    cust_path = OUTPUT_DIR / "customer_info.csv"
    cic_path = OUTPUT_DIR / "cic_bureau.csv"
    txn_path = OUTPUT_DIR / "transaction_history.csv"

    print("Writing CSV files...")
    df_cust.to_csv(cust_path, index=False)
    df_cic.to_csv(cic_path, index=False)
    df_txn.to_csv(txn_path, index=False)

    elapsed = time.perf_counter() - t0
    set_cust = set(df_cust["customer_id"])
    set_cic = set(df_cic["customer_id"])
    set_txn = set(df_txn["customer_id"])
    union_all = set_cust | set_cic | set_txn

    print(f"\nCompleted in {elapsed:.1f}s. Saved files:")
    for p, df in [(cust_path, df_cust), (cic_path, df_cic), (txn_path, df_txn)]:
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"  - {p.name:28s} | {len(df):>10,} rows | {df['customer_id'].nunique():>7,} unique IDs | {df.shape[1]:>2d} cols | {size_mb:6.2f} MB")

    print(f"\nTotal unique customer_id across union of 3 CSVs: {len(union_all):,}")
    print(f"  - In all 3 CSVs                   : {len(set_cust & set_cic & set_txn):,}")
    print(f"  - customer_info + cic_bureau only : {len((set_cust & set_cic) - set_txn):,}")
    print(f"  - customer_info + txn only        : {len((set_cust & set_txn) - set_cic):,}")
    print(f"  - customer_info only              : {len(set_cust - set_cic - set_txn):,}")
    print(f"  - cic_bureau only (unmatched)     : {len(set_cic - set_cust - set_txn):,}")
    print(f"  - transaction only (unmatched)    : {len(set_txn - set_cust - set_cic):,}")
    print(f"  - cic + txn only (unmatched)      : {len((set_cic & set_txn) - set_cust):,}")
    print(f"\nBooked portfolio 12m default rate   : {df_cust['default_12m'].mean():.2%} ({df_cust['default_12m'].sum():,} bads)")


if __name__ == "__main__":
    main()
