"""Unit tests for the ratio engine."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from corporate_risk.ratios import compute_all_ratios
from corporate_risk.utils import safe_div


def _sample_panel() -> pd.DataFrame:
    rows = [
        # ticker A: simple, clean numbers
        dict(ticker="A", company_name="Acme", sector="Tech", industry="Soft",
             fiscal_year=2021, revenue=1000.0, total_assets=2000.0,
             current_assets=800.0, current_liabilities=400.0, cash=200.0,
             total_liabilities=1200.0, total_debt=500.0,
             shareholders_equity=800.0, net_income=120.0,
             operating_income=150.0, interest_expense=25.0,
             operating_cash_flow=180.0),
        dict(ticker="A", company_name="Acme", sector="Tech", industry="Soft",
             fiscal_year=2022, revenue=1100.0, total_assets=2200.0,
             current_assets=900.0, current_liabilities=500.0, cash=250.0,
             total_liabilities=1300.0, total_debt=600.0,
             shareholders_equity=900.0, net_income=140.0,
             operating_income=170.0, interest_expense=30.0,
             operating_cash_flow=210.0),
        # ticker B: zero-divisor edge case
        dict(ticker="B", company_name="Beta", sector="Tech", industry="Soft",
             fiscal_year=2022, revenue=0.0, total_assets=500.0,
             current_assets=100.0, current_liabilities=0.0, cash=10.0,
             total_liabilities=100.0, total_debt=0.0,
             shareholders_equity=400.0, net_income=-10.0,
             operating_income=-5.0, interest_expense=0.0,
             operating_cash_flow=-20.0),
    ]
    return pd.DataFrame(rows)


def test_safe_div_handles_zero_and_nan():
    s_num = pd.Series([10, 5, np.nan, 0])
    s_den = pd.Series([2, 0, 1, 5])
    out = safe_div(s_num, s_den)
    assert out.iloc[0] == 5.0
    assert math.isnan(out.iloc[1])
    assert math.isnan(out.iloc[2])
    assert out.iloc[3] == 0.0


def test_solvency_ratios_match_hand_computed_values():
    panel = _sample_panel()
    df = compute_all_ratios(panel)
    a_2021 = df[(df["ticker"] == "A") & (df["fiscal_year"] == 2021)].iloc[0]
    assert math.isclose(a_2021["debt_to_assets"], 500.0 / 2000.0)
    assert math.isclose(a_2021["debt_to_equity"], 500.0 / 800.0)
    assert math.isclose(a_2021["interest_coverage"], 150.0 / 25.0)
    assert math.isclose(a_2021["ocf_to_debt"], 180.0 / 500.0)
    assert math.isclose(a_2021["current_ratio"], 800.0 / 400.0)
    assert math.isclose(a_2021["net_margin"], 120.0 / 1000.0)


def test_growth_uses_prior_year():
    panel = _sample_panel()
    df = compute_all_ratios(panel)
    a_2022 = df[(df["ticker"] == "A") & (df["fiscal_year"] == 2022)].iloc[0]
    assert math.isclose(a_2022["revenue_growth"], (1100 - 1000) / 1000)
    assert math.isclose(a_2022["debt_growth"], (600 - 500) / 500)
    # No prior year for B -> growth is NaN.
    b = df[df["ticker"] == "B"].iloc[0]
    assert math.isnan(b["revenue_growth"])


def test_zero_divisor_returns_nan():
    panel = _sample_panel()
    df = compute_all_ratios(panel)
    b = df[df["ticker"] == "B"].iloc[0]
    # revenue=0 -> net_margin should be NaN, not inf
    assert math.isnan(b["net_margin"])
    # interest_expense=0 -> interest_coverage NaN, not inf
    assert math.isnan(b["interest_coverage"])
    # total_debt=0 -> ocf_to_debt NaN, not inf
    assert math.isnan(b["ocf_to_debt"])


def test_negative_ocf_flag_correct():
    panel = _sample_panel()
    df = compute_all_ratios(panel)
    b = df[df["ticker"] == "B"].iloc[0]
    assert b["negative_ocf_flag"] == 1.0
    a_2021 = df[(df["ticker"] == "A") & (df["fiscal_year"] == 2021)].iloc[0]
    assert a_2021["negative_ocf_flag"] == 0.0
