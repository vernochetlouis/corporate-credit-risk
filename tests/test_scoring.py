"""Unit tests for the explainable scoring engine."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from corporate_risk.scoring import _piecewise_score, compute_risk_scores


def test_piecewise_endpoints_and_interpolation():
    thr = [0.0, 0.5, 1.0]
    sc = [0, 50, 100]
    assert _piecewise_score(-1.0, thr, sc) == 0
    assert _piecewise_score(0.0, thr, sc) == 0
    assert _piecewise_score(0.25, thr, sc) == 25
    assert _piecewise_score(0.5, thr, sc) == 50
    assert _piecewise_score(0.75, thr, sc) == 75
    assert _piecewise_score(1.0, thr, sc) == 100
    assert _piecewise_score(5.0, thr, sc) == 100


def test_piecewise_continuity_at_last_threshold():
    """Regression: the old function jumped from ~75 to 100 at the last
    threshold. The new len(scores)==len(thresholds) convention must
    produce a continuous mapping."""
    thr = [0.10, 0.30, 0.50, 0.70, 1.00]
    sc = [0, 25, 50, 75, 100]
    just_below = _piecewise_score(0.699, thr, sc)
    at_thr = _piecewise_score(0.70, thr, sc)
    # the curve should be continuous: |delta| over a 0.001 step is small
    assert abs(at_thr - just_below) < 1.0, (
        f"Discontinuity detected: just_below={just_below}, at_thr={at_thr}"
    )


def test_piecewise_validates_length_mismatch():
    import pytest
    with pytest.raises(ValueError):
        _piecewise_score(0.5, [0.0, 1.0], [0, 50, 100])


def test_piecewise_nan_returns_nan():
    out = _piecewise_score(float("nan"), [0.0, 1.0], [0, 100])
    assert math.isnan(out)


def test_compute_risk_scores_produces_expected_columns():
    df = pd.DataFrame([
        dict(ticker="A", sector="Tech", fiscal_year=2022,
             debt_to_assets=0.10, liabilities_to_assets=0.20,
             debt_to_equity=0.20, interest_coverage=15.0,
             ocf_to_debt=0.60, current_ratio=2.5, cash_to_assets=0.30,
             working_capital_to_assets=0.30,
             ocf_to_current_liabilities=1.5,
             net_margin=0.30, operating_margin=0.30,
             return_on_assets=0.20, return_on_equity=0.40,
             cash_flow_margin=0.30, revenue_growth=0.20,
             net_income_growth=0.40, debt_growth=0.00,
             margin_deterioration=-0.05, negative_ocf_flag=0.0,
             sector_zscore_aggregate=-1.5, isolation_forest_score=-0.10),
        dict(ticker="B", sector="Tech", fiscal_year=2022,
             debt_to_assets=0.80, liabilities_to_assets=0.90,
             debt_to_equity=4.0, interest_coverage=0.5,
             ocf_to_debt=0.01, current_ratio=0.5, cash_to_assets=0.01,
             working_capital_to_assets=-0.10,
             ocf_to_current_liabilities=0.05,
             net_margin=-0.10, operating_margin=-0.10,
             return_on_assets=-0.05, return_on_equity=-0.10,
             cash_flow_margin=-0.10, revenue_growth=-0.20,
             net_income_growth=-0.40, debt_growth=0.40,
             margin_deterioration=0.10, negative_ocf_flag=1.0,
             sector_zscore_aggregate=2.5, isolation_forest_score=0.30),
    ])

    out = compute_risk_scores(df)
    for col in ["risk_score", "risk_band", "block_solvency", "block_liquidity",
                "block_profitability", "block_deterioration", "block_anomaly",
                "contrib_solvency"]:
        assert col in out.columns, col

    score_a = out.loc[out["ticker"] == "A", "risk_score"].iloc[0]
    score_b = out.loc[out["ticker"] == "B", "risk_score"].iloc[0]
    # Sanity: B (stressed) is much riskier than A (healthy).
    assert score_b > score_a
    assert 0 <= score_a <= 100
    assert 0 <= score_b <= 100
    # A is healthy => Low band, B is stressed => High or Critical
    assert out.loc[out["ticker"] == "A", "risk_band"].iloc[0] in {"Low", "Moderate"}
    assert out.loc[out["ticker"] == "B", "risk_band"].iloc[0] in {"High", "Critical", "Elevated"}


def test_missing_inputs_handled_neutrally():
    # All ratios missing -> with neutral_50 policy the score should be ~50.
    df = pd.DataFrame([dict(ticker="X", sector="Tech", fiscal_year=2022)])
    out = compute_risk_scores(df)
    assert math.isclose(out["risk_score"].iloc[0], 50.0, abs_tol=1e-6)
