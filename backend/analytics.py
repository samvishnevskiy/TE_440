"""Analytical summaries, cross-state comparisons, and Milestone 2 regressions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from xgboost import XGBRegressor

from .data_loader import DataStore


def _safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    return float(val)


def _safe_int(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    return int(round(float(val)))


def build_bls_summary(store: DataStore, area: str | None = None) -> dict[str, Any]:
    """Build KPIs, major group summaries, top occupations, and US benchmark comparisons."""
    if store.bls_df.empty:
        return {"loaded": False}

    target_area = area or store.primary_area
    latest_year = max(store.bls_years) if store.bls_years else "2025"

    area_all = store.bls_df[
        (store.bls_df["AREA_TITLE"] == target_area) & (store.bls_df["year"] == latest_year)
    ].copy()
    if area_all.empty:
        return {"loaded": False, "area": target_area}

    total_row = area_all[area_all["O_GROUP"] == "total"]
    detailed = area_all[area_all["O_GROUP"] == "detailed"].copy()
    major = area_all[area_all["O_GROUP"] == "major"].copy()

    # Merge US benchmark for comparison
    if not store.us_benchmarks_df.empty:
        detailed = detailed.merge(store.us_benchmarks_df, on="OCC_CODE", how="left")
        detailed["wage_diff_vs_us"] = detailed["A_MEDIAN"] - detailed["US_A_MEDIAN"]
        detailed["wage_pct_vs_us"] = np.where(
            detailed["US_A_MEDIAN"].notna() & (detailed["US_A_MEDIAN"] > 0),
            ((detailed["A_MEDIAN"] - detailed["US_A_MEDIAN"]) / detailed["US_A_MEDIAN"]) * 100.0,
            np.nan,
        )
    else:
        detailed["US_A_MEDIAN"] = np.nan
        detailed["wage_diff_vs_us"] = np.nan
        detailed["wage_pct_vs_us"] = np.nan

    total_emp = (
        _safe_int(total_row["TOT_EMP"].iloc[0])
        if not total_row.empty and pd.notna(total_row["TOT_EMP"].iloc[0])
        else _safe_int(detailed["TOT_EMP"].sum())
    )
    overall_median_wage = (
        _safe_float(total_row["A_MEDIAN"].iloc[0])
        if not total_row.empty and pd.notna(total_row["A_MEDIAN"].iloc[0])
        else _safe_float(detailed["A_MEDIAN"].median())
    )
    overall_mean_wage = (
        _safe_float(total_row["A_MEAN"].iloc[0])
        if not total_row.empty and pd.notna(total_row["A_MEAN"].iloc[0])
        else _safe_float(detailed["A_MEAN"].mean())
    )

    # Major group breakdown for bar charts
    major_sorted = major.sort_values("A_MEDIAN", ascending=False)
    major_groups = [
        {
            "occ_code": row["OCC_CODE"],
            "occ_title": row["OCC_TITLE"].replace(" Occupations", ""),
            "full_title": row["OCC_TITLE"],
            "tot_emp": _safe_int(row["TOT_EMP"]),
            "jobs_1000": _safe_float(row["JOBS_1000"]),
            "a_median": _safe_float(row["A_MEDIAN"]),
            "a_mean": _safe_float(row["A_MEAN"]),
            "loc_quotient": _safe_float(row["LOC_QUOTIENT"]),
        }
        for _, row in major_sorted.iterrows()
    ]

    # Top paying detailed occupations (exclude topcoded NaNs, sort by A_MEDIAN)
    top_paying_df = detailed[detailed["A_MEDIAN"].notna()].sort_values("A_MEDIAN", ascending=False).head(15)
    top_paying = _format_occ_records(top_paying_df)

    # Highest employment detailed occupations
    top_employed_df = detailed[detailed["TOT_EMP"].notna()].sort_values("TOT_EMP", ascending=False).head(15)
    top_employed = _format_occ_records(top_employed_df)

    # Highest concentration vs US (LOC_QUOTIENT) among substantial occupations (TOT_EMP >= 5000)
    high_lq_df = (
        detailed[(detailed["LOC_QUOTIENT"].notna()) & (detailed["TOT_EMP"].fillna(0) >= 5000)]
        .sort_values("LOC_QUOTIENT", ascending=False)
        .head(15)
    )
    high_concentration = _format_occ_records(high_lq_df)

    # Areas list for selector
    available_areas = sorted(store.bls_df["AREA_TITLE"].dropna().unique().tolist())

    return {
        "loaded": True,
        "area": target_area,
        "year": latest_year,
        "has_chicago_msa": store.has_chicago_msa,
        "has_national_file": store.has_national_file,
        "available_areas": available_areas,
        "kpis": {
            "total_employment": total_emp,
            "detailed_occupation_count": int(len(detailed)),
            "major_group_count": int(len(major)),
            "overall_median_wage": overall_median_wage,
            "overall_mean_wage": overall_mean_wage,
            "jobs_1000_sum": round(float(detailed["JOBS_1000"].dropna().sum()), 2),
        },
        "major_groups": major_groups,
        "top_paying": top_paying,
        "top_employed": top_employed,
        "high_concentration": high_concentration,
    }


def _format_occ_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        records.append(
            {
                "occ_code": row["OCC_CODE"],
                "occ_title": row["OCC_TITLE"],
                "major_code": row.get("MAJOR_CODE", ""),
                "o_group": row["O_GROUP"],
                "tot_emp": _safe_int(row.get("TOT_EMP")),
                "jobs_1000": _safe_float(row.get("JOBS_1000")),
                "loc_quotient": _safe_float(row.get("LOC_QUOTIENT")),
                "a_mean": _safe_float(row.get("A_MEAN")),
                "a_median": _safe_float(row.get("A_MEDIAN")),
                "a_pct10": _safe_float(row.get("A_PCT10")),
                "a_pct25": _safe_float(row.get("A_PCT25")),
                "a_pct75": _safe_float(row.get("A_PCT75")),
                "a_pct90": _safe_float(row.get("A_PCT90")),
                "us_a_median": _safe_float(row.get("US_A_MEDIAN")),
                "wage_pct_vs_us": round(float(row["wage_pct_vs_us"]), 2)
                if pd.notna(row.get("wage_pct_vs_us"))
                else None,
                "wage_topcoded": bool(row.get("wage_topcoded", False)),
            }
        )
    return records


def build_milestone2_analytics(store: DataStore, area: str | None = None, bin_size: int = 15000) -> dict[str, Any]:
    """Reproduce & improve Milestone 2 wage-vs-employment models (Linear, Exp, Poly-3, XGBoost + Binned)."""
    if store.bls_df.empty:
        return {"loaded": False}

    target_area = area or store.primary_area
    latest_year = max(store.bls_years) if store.bls_years else "2025"
    df = store.bls_df[
        (store.bls_df["AREA_TITLE"] == target_area)
        & (store.bls_df["year"] == latest_year)
        & (store.bls_df["O_GROUP"] == "detailed")
    ].copy()

    df = df[df["A_MEDIAN"].notna() & df["JOBS_1000"].notna() & (df["JOBS_1000"] > 0)].copy()
    if len(df) < 10:
        return {"loaded": False, "area": target_area, "error": "Not enough numeric observations."}

    df = df.sort_values("A_MEDIAN", ascending=True).reset_index(drop=True)
    x = df[["A_MEDIAN"]].to_numpy(dtype=float)
    y = df["JOBS_1000"].to_numpy(dtype=float)

    # 1. Linear regression: JOBS_1000 ~ A_MEDIAN
    lin = LinearRegression().fit(x, y)
    lin_pred = lin.predict(x)

    # 2. Exponential regression: log(JOBS_1000) ~ A_MEDIAN
    exp_model = LinearRegression().fit(x, np.log(y))
    exp_pred = np.exp(exp_model.predict(x))

    # 3. Degree-3 polynomial regression (scaled wage in $100k to avoid numerical blowup)
    x_scaled = x / 100_000.0
    poly = PolynomialFeatures(degree=3, include_bias=False)
    x_poly = poly.fit_transform(x_scaled)
    poly_model = LinearRegression().fit(x_poly, y)
    poly_pred = np.clip(poly_model.predict(x_poly), 0.0, None)

    # 4. XGBoost Regressor (controlled depth to reduce overfitting vs Milestone 2 raw default)
    xgb = XGBRegressor(
        n_estimators=60,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.85,
        random_state=42,
    )
    xgb.fit(x, y)
    xgb_pred = np.clip(xgb.predict(x), 0.0, None)

    def mae(preds: np.ndarray) -> float:
        return round(float(np.mean(np.abs(y - preds))), 4)

    # Binned income-bracket distribution (Milestone 2 Q3 improvement)
    safe_bin = max(5000, min(50000, int(bin_size)))
    df["wage_bin"] = (df["A_MEDIAN"] // safe_bin) * safe_bin
    binned = (
        df.groupby("wage_bin", as_index=False)
        .agg(
            total_jobs_1000=("JOBS_1000", "sum"),
            avg_jobs_1000=("JOBS_1000", "mean"),
            occupation_count=("OCC_CODE", "count"),
        )
        .sort_values("wage_bin")
    )

    return {
        "loaded": True,
        "area": target_area,
        "year": latest_year,
        "observation_count": int(len(df)),
        "scatter": {
            "a_median": [round(float(v), 0) for v in df["A_MEDIAN"]],
            "jobs_1000": [round(float(v), 3) for v in y],
            "occ_title": df["OCC_TITLE"].tolist(),
            "occ_code": df["OCC_CODE"].tolist(),
        },
        "models": {
            "linear": {"mae": mae(lin_pred), "predictions": [round(float(v), 3) for v in lin_pred]},
            "exponential": {"mae": mae(exp_pred), "predictions": [round(float(v), 3) for v in exp_pred]},
            "polynomial_deg3": {"mae": mae(poly_pred), "predictions": [round(float(v), 3) for v in poly_pred]},
            "xgboost": {"mae": mae(xgb_pred), "predictions": [round(float(v), 3) for v in xgb_pred]},
        },
        "binned_distribution": {
            "bin_size": safe_bin,
            "wage_bin_start": [int(v) for v in binned["wage_bin"]],
            "wage_bin_label": [f"${int(v/1000)}k-${int((v+safe_bin)/1000)}k" for v in binned["wage_bin"]],
            "total_jobs_1000": [round(float(v), 3) for v in binned["total_jobs_1000"]],
            "avg_jobs_1000": [round(float(v), 3) for v in binned["avg_jobs_1000"]],
            "occupation_count": [int(v) for v in binned["occupation_count"]],
        },
    }


