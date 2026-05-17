"""Unit tests for the stress-testing module."""

from __future__ import annotations

import pandas as pd

from corporate_risk.stress_testing import Scenario, _apply_shock, run_scenarios


def _panel() -> pd.DataFrame:
    return pd.DataFrame([
        dict(ticker="A", company_name="Acme", sector="Tech", industry="Soft",
             fiscal_year=2022, revenue=1000.0, total_assets=2000.0,
             current_assets=800.0, current_liabilities=400.0, cash=200.0,
             total_liabilities=1200.0, total_debt=500.0,
             shareholders_equity=800.0, net_income=120.0,
             operating_income=150.0, interest_expense=25.0,
             operating_cash_flow=180.0),
        dict(ticker="A", company_name="Acme", sector="Tech", industry="Soft",
             fiscal_year=2021, revenue=900.0, total_assets=1900.0,
             current_assets=700.0, current_liabilities=350.0, cash=180.0,
             total_liabilities=1100.0, total_debt=480.0,
             shareholders_equity=720.0, net_income=100.0,
             operating_income=130.0, interest_expense=22.0,
             operating_cash_flow=160.0),
    ])


def test_shock_propagates_delta_to_targets():
    df = _panel().iloc[[0]].copy()
    sc = Scenario(name="rev", field="revenue", multiplier=0.8,
                  propagate_to=("net_income", "operating_income"),
                  kind="income_positive")
    shocked = _apply_shock(df, sc)
    # revenue 1000 -> 800 (delta = -200)
    assert shocked.iloc[0]["revenue"] == 800
    # net_income 120 + (-200) = -80
    assert shocked.iloc[0]["net_income"] == -80
    # operating_income 150 + (-200) = -50
    assert shocked.iloc[0]["operating_income"] == -50


def test_interest_expense_shock_reduces_net_income():
    """Regression test: interest_expense propagation must SUBTRACT the
    delta because interest is a deduction from income, not an income
    source."""
    df = _panel().iloc[[0]].copy()
    # interest_expense 25 * 1.5 = 37.5 (delta = +12.5)
    sc = Scenario(name="rate", field="interest_expense", multiplier=1.5,
                  propagate_to=("net_income",),
                  kind="income_negative")
    shocked = _apply_shock(df, sc)
    assert shocked.iloc[0]["interest_expense"] == 37.5
    # net_income 120 - 12.5 = 107.5 (rates UP, earnings DOWN)
    assert shocked.iloc[0]["net_income"] == 107.5


def test_scenario_kind_validation():
    """Unknown kind must fail loudly."""
    import pytest
    df = _panel().iloc[[0]].copy()
    sc = Scenario(name="x", field="revenue", multiplier=0.9,
                  propagate_to=("net_income",),
                  kind="bogus_value")
    with pytest.raises(ValueError):
        _apply_shock(df, sc)


def test_run_scenarios_only_keeps_latest_year_and_increases_risk():
    panel = _panel()
    sc = Scenario(name="big_shock", field="revenue", multiplier=0.5,
                  propagate_to=("net_income", "operating_income"),
                  label="50% revenue drop")
    out = run_scenarios(panel, [sc])
    # Only one row per ticker (latest year = 2022)
    assert (out["fiscal_year"] == 2022).all()
    assert len(out) == 1
    row = out.iloc[0]
    # The stressed score should be higher than the base for a destructive shock.
    assert row["risk_score_stressed"] >= row["risk_score_base"]
    assert "scenario" in out.columns


def test_default_scenarios_yields_six_runs():
    from corporate_risk.stress_testing import default_scenarios
    scs = default_scenarios()
    # 3 fields x 2 multipliers each in scoring_rules.yml
    assert len(scs) == 6
