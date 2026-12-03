"""Tests for analytics summary and Milestone 2 fits."""

import pandas as pd

from backend.analytics import build_bls_summary, build_milestone2_analytics
from backend.data_loader import DataStore, clean_bls_dataframe


def _sample_store() -> DataStore:
    rows = []
    # 12 synthetic detailed occupations + 2 major + 1 total
    for i in range(12):
        wage = 40000 + i * 10000
        jobs = max(1.0, 25.0 - i * 1.6)
        rows.append(
            {
                "AREA": 17,
                "AREA_TITLE": "Illinois",
                "AREA_TYPE": 2,
                "PRIM_STATE": "IL",
                "OCC_CODE": f"15-12{i:02d}",
                "OCC_TITLE": f"Tech Role {i}",
                "O_GROUP": "detailed",
                "TOT_EMP": int(jobs * 6000),
                "JOBS_1000": jobs,
                "LOC_QUOTIENT": 1.0 + i * 0.05,
                "A_MEAN": wage + 4000,
                "A_MEDIAN": wage,
                "A_PCT25": wage - 10000,
                "A_PCT75": wage + 15000,
            }
        )
    rows.append(
        {
            "AREA": 17,
            "AREA_TITLE": "Illinois",
            "AREA_TYPE": 2,
            "PRIM_STATE": "IL",
            "OCC_CODE": "15-0000",
            "OCC_TITLE": "Computer and Mathematical Occupations",
            "O_GROUP": "major",
            "TOT_EMP": 180000,
            "JOBS_1000": 30.0,
            "LOC_QUOTIENT": 1.15,
            "A_MEAN": 110000,
            "A_MEDIAN": 103000,
        }
    )
    rows.append(
        {
            "AREA": 17,
            "AREA_TITLE": "Illinois",
            "AREA_TYPE": 2,
            "PRIM_STATE": "IL",
            "OCC_CODE": "00-0000",
            "OCC_TITLE": "All Occupations",
            "O_GROUP": "total",
            "TOT_EMP": 6000000,
            "JOBS_1000": 1000.0,
            "LOC_QUOTIENT": 1.0,
            "A_MEAN": 68000,
            "A_MEDIAN": 54000,
        }
    )
    cleaned = clean_bls_dataframe(pd.DataFrame(rows))
    store = DataStore(
        bls_df=cleaned,
        bls_files=["sample.xlsx"],
        primary_area="Illinois",
        bls_years=["2025"],
    )
    store.us_benchmarks_df = store._compute_benchmarks(cleaned)
    return store


def test_build_bls_summary_and_milestone2():
    store = _sample_store()
    summary = build_bls_summary(store)
    assert summary["loaded"] is True
    assert summary["kpis"]["total_employment"] == 6000000
    assert summary["kpis"]["detailed_occupation_count"] == 12
    assert len(summary["major_groups"]) == 1

    m2 = build_milestone2_analytics(store, bin_size=20000)
    assert m2["loaded"] is True
    assert m2["observation_count"] == 12
    assert set(m2["models"].keys()) == {"linear", "exponential", "polynomial_deg3", "xgboost"}
    assert len(m2["binned_distribution"]["wage_bin_label"]) >= 3
