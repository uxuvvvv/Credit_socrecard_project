"""
Production Retail Credit Scoring CLI (`scripts/predict.py`)
============================================================
Standalone, decoupled end-to-end raw-to-score inference pipeline for both
promoted retail credit scorecards:
  - Model 2 (`M3_Bal`): Combined 16-feature scorecard using all 3 sources + DTI.
  - Model 1 (`Modular Auto-Routed`): 3-source modular sub-scorecards (S1/S2/S3)
    automatically routed by live data availability:
      * Full (all 3 sources):      S1=15%, S2=35%, S3=50%
      * Thin-File (No CIC):        S1=30%, S2=0%,  S3=70%
      * New-to-Bank (No Txn):      S1=40%, S2=60%, S3=0%
      * S1_Only (No CIC & No Txn): S1=100% standalone sub-scorecard

Zero Runtime Coupling:
  Reads ONLY frozen production artifacts under `data/woe/` and `data/scorecard/`
  (no Jupyter notebooks, `openpyxl`, or `scikit-learn` needed at inference time).

Usage:
  python scripts/predict.py ^
      --customer-info data/future_2025/customer_info_2025.csv ^
      --cic-bureau data/future_2025/cic_bureau_2025.csv ^
      --transactions data/future_2025/transaction_history_2025.csv ^
      --output data/future_2025/scored_2025.csv ^
      --export-bins-csv data/future_2025/scored_2025_bins.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "data"


def load_scoring_artifacts(artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR) -> dict[str, Any]:
    """Load frozen DP bin rules, scorecard point tables, grades, and runtime config."""
    root = Path(artifacts_dir)
    woe_dir = root / "woe"
    sc_dir = root / "scorecard"

    bin_rules = json.loads((woe_dir / "woe_bin_rules.json").read_text(encoding="utf-8"))
    runtime_cfg = json.loads((sc_dir / "scorecard_runtime_config.json").read_text(encoding="utf-8"))
    sc_m2 = pd.read_csv(sc_dir / "scorecard_model2_combined_m3.csv")
    sc_m1_sub = pd.read_csv(sc_dir / "scorecard_model1_separated_subscorecards.csv")
    grades_df = pd.read_csv(sc_dir / "scorecard_risk_grades.csv")

    return {
        "bin_rules": bin_rules,
        "runtime_cfg": runtime_cfg,
        "sc_m2": sc_m2,
        "sc_m1_sub": sc_m1_sub,
        "grades_df": grades_df,
    }


def clean_raw_tables(
    df_cust_raw: pd.DataFrame,
    df_cic_raw: pd.DataFrame,
    df_txn_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """
    Replicate NB 1 leak-free cleaning rules identically in strict production order:
      1. Look-ahead guard BEFORE CIC deduplication (`cic_report_date <= snapshot_date`).
      2. Transaction deduplication (`txn_id`) & pre-snapshot guard (`txn_date <= snapshot_date`).
      3. Categorical whitespace/alias standardization.
      4. Cross-field employment tenure sanity filter (`< 0` or `> (age - 16) * 12` -> NaN).
      5. Unit-error fix (`< 1M VND -> x1,000`) inside standalone `monthly_income_vnd`,
         kept strictly separated from `monthly_income_verified_vnd` (payroll-verified).
      6. Retain valid `cic_credit_utilization_ratio > 1.0` (never null out over-limit signal).
    """
    cust = df_cust_raw.copy()
    cic = df_cic_raw.copy()
    txn = df_txn_raw.copy()

    cust["snapshot_date"] = pd.to_datetime(cust["snapshot_date"])
    cic["cic_report_date"] = pd.to_datetime(cic["cic_report_date"])
    txn["txn_date"] = pd.to_datetime(txn["txn_date"])

    # 1) Remove post-snapshot CIC reports FIRST, then keep latest valid pre-snapshot pull
    cic_with_snap = cic.merge(cust[["customer_id", "snapshot_date"]], on="customer_id", how="left")
    days_diff = (cic_with_snap["cic_report_date"] - cic_with_snap["snapshot_date"]).dt.days
    post_snap_mask = days_diff > 0
    n_post_snap_cic = int(post_snap_mask.sum())

    cic_valid = cic_with_snap.loc[~post_snap_mask].drop(columns=["snapshot_date"])
    cic_before_dedup = len(cic_valid)
    cic = (
        cic_valid.sort_values("cic_report_date")
        .drop_duplicates(subset="customer_id", keep="last")
        .reset_index(drop=True)
    )
    n_dup_cic = cic_before_dedup - len(cic)

    # 2) Deduplicate ingested transaction records and guard against future-dated rows
    txn_before_dedup = len(txn)
    txn = txn.drop_duplicates(subset="txn_id", keep="first").reset_index(drop=True)
    n_dup_txn = txn_before_dedup - len(txn)

    # 3) Normalize categorical string drift consistently with NB 1 Cell 16
    if "gender" in cust.columns:
        cust["gender"] = (
            cust["gender"].str.strip().str.lower()
            .replace({"m": "M", "male": "M", "f": "F", "female": "F"})
        )
    if "marital_status" in cust.columns:
        cust["marital_status"] = cust["marital_status"].str.strip()
    if "region" in cust.columns:
        cust["region"] = (
            cust["region"].str.strip()
            .replace({
                "hcmc": "HCMC", "HCM": "HCMC", "Ho Chi Minh": "HCMC",
                "hanoi": "Hanoi", "HN": "Hanoi", "Ha Noi": "Hanoi",
            })
        )
    cust["employment_type"] = (
        cust["employment_type"].str.strip()
        .replace({
            "salaried_private": "Salaried_Private",
            "Salaried Private": "Salaried_Private",
            "Self Employed": "Self_Employed",
        })
    )
    if "housing_status" in cust.columns:
        cust["housing_status"] = cust["housing_status"].str.strip()
    if "product_type" in cust.columns:
        cust["product_type"] = cust["product_type"].str.strip()
    if "channel" in txn.columns:
        txn["channel"] = (
            txn["channel"].str.strip()
            .replace({"MOBILE": "MOBILE_APP", "mobile_app": "MOBILE_APP", "pos": "POS"})
        )

    # 4) Remove sentinel (-1) and age-impossible employment tenures (> (age - 16) * 12)
    invalid_tenure = (
        (cust["employment_tenure_months"] < 0)
        | (cust["employment_tenure_months"] > (cust["age"] - 16) * 12)
    )
    n_invalid_tenure = int(invalid_tenure.sum())
    cust.loc[invalid_tenure, "employment_tenure_months"] = np.nan

    # 5) Standalone Source 1 unit fix (< 1M -> x1,000) without cross-source payroll imputation
    unit_err_mask = cust["monthly_income_vnd"] < 1_000_000
    n_income_unit_fixed = int(unit_err_mask.sum())
    cust.loc[unit_err_mask, "monthly_income_vnd"] = cust.loc[unit_err_mask, "monthly_income_vnd"] * 1_000

    # Separate verified income track (fills missing declared income from SUCCESS SALARY_CREDIT)
    # strictly for cross-table Combined ratios (`dti_cic`), preserving Source 1 independence.
    salary_median = (
        txn.loc[(txn["txn_type"] == "SALARY_CREDIT") & (txn["txn_status"] == "SUCCESS")]
        .groupby("customer_id")["amount_vnd"]
        .median()
    )
    cust["monthly_income_verified_vnd"] = cust["monthly_income_vnd"].copy()
    mapped_salary = cust["customer_id"].map(salary_median)
    fill_verified = cust["monthly_income_verified_vnd"].isna() & mapped_salary.notna()
    cust.loc[fill_verified, "monthly_income_verified_vnd"] = mapped_salary[fill_verified]

    stats = {
        "n_post_snap_cic_dropped": n_post_snap_cic,
        "n_dup_cic_dropped": n_dup_cic,
        "n_dup_txn_dropped": n_dup_txn,
        "n_invalid_tenure_nulled": n_invalid_tenure,
        "n_income_unit_fixed": n_income_unit_fixed,
        "n_verified_income_imputed": int(fill_verified.sum()),
    }
    return cust, cic, txn, stats


def engineer_features(
    cust: pd.DataFrame,
    cic: pd.DataFrame,
    txn: pd.DataFrame,
    npl_debt_group_threshold: int = 3,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Compute the exact 21 scorecard predictors + availability & NPL policy flags.

    Key Domain Rules (Replicating NB 2 & Credit Policy):
      - `card_utilization == -1.0` encodes "No Credit Card" separately from `NaN` ("No CIC").
      - Cashflows, `cash_adv_count`, `high_risk_count`, and `salary_count` count strictly
        `txn_status == "SUCCESS"` settled transactions; `nsf_count` counts `FAILED_NSF` only.
      - `bal_end` sorts deterministically by `["customer_id", "txn_date", "txn_id"]`.
      - `policy_knockout_npl = True` flags active NPLs (`cic_debt_group_current >= 3`)
        while preserving rows for diagnostic scoring.
    """
    # --- Source 1 Standalone Features ---
    cust_fe = cust[["customer_id", "snapshot_date", "age", "product_type", "housing_status",
                    "employment_type", "employment_tenure_months", "monthly_income_vnd",
                    "monthly_income_verified_vnd", "num_dependents"]].copy()
    cust_fe["income_per_dependent"] = (
        cust_fe["monthly_income_vnd"] / (cust_fe["num_dependents"].fillna(0) + 1.0)
    )

    # --- Source 2 Standalone Features (CIC Bureau) ---
    cic_cols_keep = [
        "customer_id", "cic_report_date", "cic_debt_group_current",
        "cic_score", "cic_num_credit_cards", "cic_card_balance_vnd", "cic_card_limit_vnd",
        "cic_credit_utilization_ratio", "cic_num_inquiries_12m", "cic_num_dpd30_last_12m",
        "cic_has_npl_history_36m", "cic_monthly_debt_obligation_vnd",
    ]
    cic_fe = cic[cic_cols_keep].copy()
    cic_fe["card_utilization"] = np.where(
        cic_fe["cic_num_credit_cards"] == 0,
        -1.0,
        cic_fe["cic_card_balance_vnd"] / cic_fe["cic_card_limit_vnd"],
    )

    # --- Source 3 Standalone Features (6-Month Pre-Snapshot Ledger) ---
    txn_merged = txn.merge(cust[["customer_id", "snapshot_date"]], on="customer_id", how="inner")
    txn_merged["days_before"] = (txn_merged["snapshot_date"] - txn_merged["txn_date"]).dt.days

    # Defensive guard against any post-snapshot transaction dates in unseen feeds
    post_snap_txn = txn_merged["days_before"] < 0
    n_post_snap_txn = int(post_snap_txn.sum())
    if n_post_snap_txn > 0:
        txn_merged = txn_merged.loc[~post_snap_txn].copy()

    txn_merged = txn_merged.sort_values(["customer_id", "txn_date", "txn_id"])
    txn_merged["ym"] = txn_merged["txn_date"].dt.to_period("M")
    txn_merged["is_recent_3m"] = txn_merged["days_before"] <= 90

    is_ok = txn_merged["txn_status"] == "SUCCESS"
    txn_merged["debit_amt"] = np.where(is_ok & (txn_merged["direction"] == "DEBIT"), txn_merged["amount_vnd"], 0.0)
    txn_merged["is_nsf"] = (txn_merged["txn_status"] == "FAILED_NSF").astype(int)
    txn_merged["is_cash_adv"] = (is_ok & (txn_merged["txn_type"] == "CASH_ADVANCE_ATM")).astype(int)
    txn_merged["is_high_risk"] = (is_ok & (txn_merged["txn_type"] == "HIGH_RISK_SPEND")).astype(int)
    txn_merged["is_salary"] = (is_ok & (txn_merged["txn_type"] == "SALARY_CREDIT")).astype(int)

    txn_fe = txn_merged.groupby("customer_id").agg(
        txn_count=("txn_id", "count"),
        active_months=("ym", "nunique"),
        total_debit=("debit_amt", "sum"),
        bal_mean=("balance_after_txn_vnd", "mean"),
        bal_end=("balance_after_txn_vnd", "last"),
        salary_count=("is_salary", "sum"),
        nsf_count=("is_nsf", "sum"),
        cash_adv_count=("is_cash_adv", "sum"),
        high_risk_count=("is_high_risk", "sum"),
    )

    recent = txn_merged.loc[txn_merged["is_recent_3m"]]
    prior = txn_merged.loc[~txn_merged["is_recent_3m"]]
    bal_recent = recent.groupby("customer_id")["balance_after_txn_vnd"].mean()
    bal_prior = prior.groupby("customer_id")["balance_after_txn_vnd"].mean()

    txn_fe["bal_trend_3m"] = bal_recent / (bal_prior + 1.0)
    txn_fe["avg_monthly_outflow"] = txn_fe["total_debit"] / txn_fe["active_months"]
    txn_fe["bal_to_monthly_outflow"] = txn_fe["bal_mean"] / (txn_fe["avg_monthly_outflow"] + 1.0)
    txn_fe = txn_fe.reset_index()

    # --- Combine onto Master Customer Table (1 row per booked customer_id) ---
    df = (
        cust_fe
        .merge(cic_fe, on="customer_id", how="left")
        .merge(txn_fe, on="customer_id", how="left")
    )
    df["dti_cic"] = df["cic_monthly_debt_obligation_vnd"] / df["monthly_income_verified_vnd"]

    df["has_cic_record"] = df["cic_report_date"].notna()
    df["has_txn_history"] = df["txn_count"].notna()
    df["policy_knockout_npl"] = (df["cic_debt_group_current"] >= npl_debt_group_threshold).fillna(False)

    return df, {"n_post_snap_txn_dropped": n_post_snap_txn}


def assign_feature_bins(
    series: pd.Series,
    rule: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized exact DP interval/category binning matching `woe_bin_rules.json`.

    Returns:
      - `bin_orders`: int64 array (`-1` signals a fallback to neutral `WoE = 0` points)
      - `bin_labels`: object array of resolved human-readable bin labels
      - `is_fallback`: boolean array flagging unseen categories or unexpected nulls
    """
    n = len(series)
    bin_orders = np.full(n, -1, dtype=np.int64)
    bin_labels = np.full(n, "Fallback_Neutral", dtype=object)

    missing_bins = [b for b in rule["bins"] if b["kind"] == "missing"]
    is_na = series.isna().to_numpy()
    if missing_bins:
        mb = missing_bins[0]
        bin_orders[is_na] = int(mb["bin_order"])
        bin_labels[is_na] = mb["bin_label"]

    if rule["is_num"]:
        vals = series.to_numpy(dtype=float)
        assigned = is_na.copy()

        # Check special sentinel codes (e.g., card_utilization == -1.0 -> "No Credit Card") first
        for b in rule["bins"]:
            if b["kind"] == "special":
                mask = (~assigned) & np.isclose(vals, float(b["special_val"]), atol=1e-9)
                bin_orders[mask] = int(b["bin_order"])
                bin_labels[mask] = b["bin_label"]
                assigned |= mask

        # Match exact open-closed DP interval rules: (-inf, hi], (lo, hi], or (lo, +inf)
        for b in rule["bins"]:
            if b["kind"] == "regular":
                lo, hi = b.get("lo"), b.get("hi")
                mask = ~assigned
                if lo is not None:
                    mask &= vals > float(lo)
                if hi is not None:
                    mask &= vals <= float(hi)
                bin_orders[mask] = int(b["bin_order"])
                bin_labels[mask] = b["bin_label"]
                assigned |= mask

        is_fallback = bin_orders == -1
    else:
        str_vals = series.astype(str).to_numpy()
        for b in rule["bins"]:
            if b["kind"] == "regular":
                cats = b.get("cats", [])
                mask = (~is_na) & np.isin(str_vals, cats)
                bin_orders[mask] = int(b["bin_order"])
                bin_labels[mask] = b["bin_label"]

        is_fallback = bin_orders == -1

    return bin_orders, bin_labels, is_fallback


def _map_grades(scores: np.ndarray, grades_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Assign 20-point PDO Risk Grade (`A-F`) and Risk Tier labels from score integers."""
    grades = np.empty(len(scores), dtype=object)
    tiers = np.empty(len(scores), dtype=object)
    for _, row in grades_df.iterrows():
        mask = (scores >= int(row["Min_Score"])) & (scores <= int(row["Max_Score"]))
        grades[mask] = row["Grade"]
        tiers[mask] = row["Risk_Tier"]
    return grades, tiers


def score_batch(
    df_feat: pd.DataFrame,
    artifacts: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Score all booked customers with both Model 2 (`M3_Bal`) and Model 1 (Auto-Routed).

    Siddiqi Score-to-PD Conversion:
      `PD = 1 / (1 + exp((Score - Offset) / Factor))`
    Modular Model 1 Roll-Up:
      `Score_M1 = round(c0 + gamma * (w1 * S1 + w2 * S2 + w3 * S3))`
    """
    bin_rules = artifacts["bin_rules"]
    cfg = artifacts["runtime_cfg"]
    sc_m2 = artifacts["sc_m2"]
    sc_m1_sub = artifacts["sc_m1_sub"]
    grades_df = artifacts["grades_df"]

    factor = float(cfg["scaling"]["factor"])
    offset = float(cfg["scaling"]["offset"])
    m2_features = cfg["model2"]["features"]
    m2_neutral = cfg["model2"]["neutral_points"]
    m1_sources = cfg["model1"]["sources"]
    m1_neutral = cfg["model1"]["neutral_points"]
    rollup_params = cfg["model1"]["rollup_params"]

    n = len(df_feat)
    all_features = sorted(set(m2_features + [f for cols in m1_sources.values() for f in cols]))

    # Resolve exact DP bins once per unique feature
    resolved_bo: dict[str, np.ndarray] = {}
    resolved_lbl: dict[str, np.ndarray] = {}
    fallback_counts = np.zeros(n, dtype=int)
    for feat in all_features:
        bo, lbl, fb = assign_feature_bins(df_feat[feat], bin_rules[feat])
        resolved_bo[feat] = bo
        resolved_lbl[feat] = lbl
        fallback_counts += fb.astype(int)

    # --- Model 2 (`M3_Bal`): Additive 16-Feature Scorecard ---
    m2_pts_matrix = np.zeros((n, len(m2_features)), dtype=int)
    m2_delta_matrix = np.zeros((n, len(m2_features)), dtype=int)

    for j, feat in enumerate(m2_features):
        grp = sc_m2.loc[sc_m2["Feature"] == feat]
        bo_to_pt = dict(zip(grp["Bin_Order"].astype(int), grp["Points"].astype(int)))
        bo_to_pt[-1] = int(m2_neutral[feat])  # Neutral WoE = 0 fallback
        pts = pd.Series(resolved_bo[feat]).map(bo_to_pt).to_numpy(dtype=int)
        m2_pts_matrix[:, j] = pts
        m2_delta_matrix[:, j] = pts - int(m2_neutral[feat])

    score_m2 = m2_pts_matrix.sum(axis=1)
    pd_m2 = 1.0 / (1.0 + np.exp((score_m2.astype(float) - offset) / factor))
    grade_m2, tier_m2 = _map_grades(score_m2, grades_df)

    # Extract Top-3 Negative Reason Codes per applicant (largest negative gap vs neutral points)
    top_drivers_m2 = np.empty(n, dtype=object)
    for i in range(n):
        deltas = m2_delta_matrix[i]
        neg_idx = np.where(deltas < 0)[0]
        if len(neg_idx) == 0:
            top_drivers_m2[i] = "None (All Neutral or Positive)"
        else:
            worst = neg_idx[np.argsort(deltas[neg_idx])[:3]]
            parts = [
                f"{m2_features[idx]} ({resolved_lbl[m2_features[idx]][i]}: {int(deltas[idx]):+d} pts)"
                for idx in worst
            ]
            top_drivers_m2[i] = "; ".join(parts)

    # --- Model 1 (Separated 3-Source Modular Auto-Routed) ---
    sub_totals: dict[str, np.ndarray] = {}
    m1_pts_cols: dict[str, np.ndarray] = {}
    for sname, cols in m1_sources.items():
        s_sum = np.zeros(n, dtype=int)
        for feat in cols:
            grp = sc_m1_sub.loc[(sc_m1_sub["Source"] == sname) & (sc_m1_sub["Feature"] == feat)]
            bo_to_pt = dict(zip(grp["Bin_Order"].astype(int), grp["Points"].astype(int)))
            bo_to_pt[-1] = int(m1_neutral[sname][feat])
            pts = pd.Series(resolved_bo[feat]).map(bo_to_pt).to_numpy(dtype=int)
            s_sum += pts
            m1_pts_cols[f"{sname}__{feat}"] = pts
        sub_totals[sname] = s_sum

    has_cic = df_feat["has_cic_record"].to_numpy(dtype=bool)
    has_txn = df_feat["has_txn_history"].to_numpy(dtype=bool)

    routing_key = np.where(
        has_cic & has_txn, "Full",
        np.where((~has_cic) & has_txn, "ThinFile",
                 np.where(has_cic & (~has_txn), "NTB", "S1_Only")),
    )
    routing_label = np.array([rollup_params[k]["label"] for k in routing_key], dtype=object)

    # Set sub-scorecards to NaN in output table when the underlying source is genuinely missing
    s1_raw = sub_totals["S1_Customer"].astype(float)
    s2_raw = np.where(has_cic, sub_totals["S2_CIC"].astype(float), np.nan)
    s3_raw = np.where(has_txn, sub_totals["S3_Transaction"].astype(float), np.nan)

    s1_calc = sub_totals["S1_Customer"].astype(float)
    s2_calc = sub_totals["S2_CIC"].astype(float)
    s3_calc = sub_totals["S3_Transaction"].astype(float)

    score_m1_float = np.zeros(n, dtype=float)
    for k, rp in rollup_params.items():
        mask = routing_key == k
        if mask.any():
            score_m1_float[mask] = (
                float(rp["c0"])
                + float(rp["gamma"]) * (
                    float(rp["w1"]) * s1_calc[mask]
                    + float(rp["w2"]) * s2_calc[mask]
                    + float(rp["w3"]) * s3_calc[mask]
                )
            )
    score_m1 = np.round(score_m1_float).astype(int)
    pd_m1 = 1.0 / (1.0 + np.exp((score_m1.astype(float) - offset) / factor))
    grade_m1, tier_m1 = _map_grades(score_m1, grades_df)

    policy_npl = df_feat["policy_knockout_npl"].to_numpy(dtype=bool)
    policy_status = np.where(
        policy_npl,
        cfg["policy"]["npl_status_label"],
        cfg["policy"]["eligible_status_label"],
    )

    scored_df = pd.DataFrame({
        "customer_id": df_feat["customer_id"],
        "snapshot_date": df_feat["snapshot_date"].dt.strftime("%Y-%m-%d"),
        "has_cic_record": has_cic.astype(int),
        "has_txn_history": has_txn.astype(int),
        "policy_knockout_npl": policy_npl,
        "policy_status": policy_status,
        "m1_routing_key": routing_key,
        "m1_routing_mode": routing_label,
        "s1_score": s1_raw.astype(int),
        "s2_score": pd.array(s2_raw, dtype="Int64"),
        "s3_score": pd.array(s3_raw, dtype="Int64"),
        "score_m1": score_m1,
        "pd_m1": np.round(pd_m1, 6),
        "grade_m1": grade_m1,
        "risk_tier_m1": tier_m1,
        "score_m2": score_m2,
        "pd_m2": np.round(pd_m2, 6),
        "grade_m2": grade_m2,
        "risk_tier_m2": tier_m2,
        "top_negative_drivers_m2": top_drivers_m2,
        "n_neutral_fallbacks": fallback_counts,
    })

    # Compact per-customer feature bin & points audit table (supports NB 6 walkthrough & NB 7 CSI/Points-Shift)
    bins_data: dict[str, Any] = {
        "customer_id": df_feat["customer_id"],
        "snapshot_date": df_feat["snapshot_date"].dt.strftime("%Y-%m-%d"),
        "policy_knockout_npl": policy_npl,
    }
    for feat in all_features:
        bins_data[f"{feat}__bin_order"] = resolved_bo[feat]
        bins_data[f"{feat}__bin_label"] = resolved_lbl[feat]
    for j, feat in enumerate(m2_features):
        bins_data[f"{feat}__pts_m2"] = m2_pts_matrix[:, j]
    for key_col, pts_arr in m1_pts_cols.items():
        bins_data[f"{key_col}__pts_m1"] = pts_arr
    bins_df = pd.DataFrame(bins_data)

    return scored_df, bins_df


def run_batch_scoring(
    customer_info_path: Path | str,
    cic_bureau_path: Path | str,
    transactions_path: Path | str,
    output_path: Path | str,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    export_bins_csv: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run full CLI scoring pipeline end-to-end and persist scored CSV outputs."""
    t0 = time.perf_counter()
    artifacts = load_scoring_artifacts(artifacts_dir)

    df_cust_raw = pd.read_csv(customer_info_path)
    df_cic_raw = pd.read_csv(cic_bureau_path)
    df_txn_raw = pd.read_csv(transactions_path)

    cust, cic, txn, clean_stats = clean_raw_tables(df_cust_raw, df_cic_raw, df_txn_raw)
    npl_thr = int(artifacts["runtime_cfg"]["policy"]["npl_debt_group_threshold"])
    df_feat, fe_stats = engineer_features(cust, cic, txn, npl_debt_group_threshold=npl_thr)
    scored_df, bins_df = score_batch(df_feat, artifacts)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(out_file, index=False)

    if export_bins_csv is not None:
        bins_file = Path(export_bins_csv)
        bins_file.parent.mkdir(parents=True, exist_ok=True)
        bins_df.to_csv(bins_file, index=False)

    elapsed = time.perf_counter() - t0
    summary = {
        "rows_scored": len(scored_df),
        "elapsed_sec": round(elapsed, 2),
        "throughput_rows_per_sec": round(len(scored_df) / max(elapsed, 1e-6), 1),
        "n_policy_knockout_npl": int(scored_df["policy_knockout_npl"].sum()),
        "n_eligible": int((~scored_df["policy_knockout_npl"]).sum()),
        "n_total_neutral_fallbacks": int(scored_df["n_neutral_fallbacks"].sum()),
        "routing_counts": scored_df["m1_routing_key"].value_counts().to_dict(),
        **clean_stats,
        **fe_stats,
    }
    return scored_df, bins_df, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Production Credit Scorecard Batch Scoring CLI (Model 2 M3_Bal + Model 1 Modular Auto-Routed)"
    )
    parser.add_argument("--customer-info", required=True, help="Path to raw customer_info CSV.")
    parser.add_argument("--cic-bureau", required=True, help="Path to raw cic_bureau CSV.")
    parser.add_argument("--transactions", required=True, help="Path to raw transaction_history CSV.")
    parser.add_argument("--output", required=True, help="Destination path for scored CSV.")
    parser.add_argument(
        "--artifacts-dir",
        default=str(DEFAULT_ARTIFACTS_DIR),
        help="Directory holding woe/ and scorecard/ runtime artifacts (default: data/).",
    )
    parser.add_argument(
        "--export-bins-csv",
        default=None,
        help="Optional path to save per-customer resolved Bin_Order, Bin_Label, and feature points CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scored_df, _, summary = run_batch_scoring(
        customer_info_path=args.customer_info,
        cic_bureau_path=args.cic_bureau,
        transactions_path=args.transactions,
        output_path=args.output,
        artifacts_dir=args.artifacts_dir,
        export_bins_csv=args.export_bins_csv,
    )

    print(
        f"Scored {summary['rows_scored']:,} customers in {summary['elapsed_sec']:.2f}s "
        f"({summary['throughput_rows_per_sec']:,.0f} rows/sec) -> {args.output}"
    )
    print(
        f"  Data Guards    : post_snap_cic={summary['n_post_snap_cic_dropped']:,}, "
        f"dup_cic={summary['n_dup_cic_dropped']:,}, dup_txn={summary['n_dup_txn_dropped']:,}, "
        f"bad_tenure={summary['n_invalid_tenure_nulled']:,}, unit_inc={summary['n_income_unit_fixed']:,}"
    )
    print(
        f"  Policy Status  : ELIGIBLE={summary['n_eligible']:,} | "
        f"POLICY_DECLINE_NPL={summary['n_policy_knockout_npl']:,}"
    )
    print(f"  M1 Auto-Routing: {summary['routing_counts']}")
    if summary["n_total_neutral_fallbacks"] > 0:
        print(f"  WARNING        : {summary['n_total_neutral_fallbacks']:,} feature value(s) fell back to neutral WoE=0 points.")
    else:
        print("  Neutral Fallbacks: 0 (100% clean DP bin/category resolution)")
    print(
        f"  Mean Scores    : Model 2 = {scored_df['score_m2'].mean():.1f} "
        f"(Implied PD {scored_df['pd_m2'].mean()*100:.2f}%) | "
        f"Model 1 = {scored_df['score_m1'].mean():.1f} "
        f"(Implied PD {scored_df['pd_m1'].mean()*100:.2f}%)"
    )


if __name__ == "__main__":
    main()
