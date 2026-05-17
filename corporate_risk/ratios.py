"""Compute financial ratios from the company-year panel."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .config import artifact, get_logger
from .utils import safe_div

_LOG = get_logger(__name__)


# Canonical input columns the ratios engine expects. Missing inputs result in
# NaN ratios rather than exceptions, so callers can run on partial data.
_REQUIRED = [
    "revenue", "total_assets", "current_assets", "current_liabilities",
    "cash", "total_liabilities", "total_debt", "shareholders_equity",
    "net_income", "operating_income", "interest_expense",
    "operating_cash_flow",
]


def _ensure_columns(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df


def compute_solvency(df: pd.DataFrame) -> pd.DataFrame:
    df = _ensure_columns(df, ["total_debt", "total_liabilities", "total_assets",
                              "shareholders_equity", "cash",
                              "operating_income", "interest_expense",
                              "operating_cash_flow"])
    df["debt_to_assets"] = safe_div(df["total_debt"], df["total_assets"])
    df["liabilities_to_assets"] = safe_div(df["total_liabilities"], df["total_assets"])
    df["debt_to_equity"] = safe_div(df["total_debt"], df["shareholders_equity"])
    df["net_debt_to_assets"] = safe_div(df["total_debt"] - df["cash"], df["total_assets"])
    df["interest_coverage"] = safe_div(df["operating_income"], df["interest_expense"].abs())
    df["ocf_to_debt"] = safe_div(df["operating_cash_flow"], df["total_debt"])
    return df


def compute_liquidity(df: pd.DataFrame) -> pd.DataFrame:
    df = _ensure_columns(df, ["current_assets", "current_liabilities",
                              "cash", "total_assets", "operating_cash_flow"])
    df["current_ratio"] = safe_div(df["current_assets"], df["current_liabilities"])
    df["cash_to_assets"] = safe_div(df["cash"], df["total_assets"])
    df["working_capital"] = df["current_assets"] - df["current_liabilities"]
    df["working_capital_to_assets"] = safe_div(df["working_capital"], df["total_assets"])
    df["ocf_to_current_liabilities"] = safe_div(df["operating_cash_flow"], df["current_liabilities"])
    return df


def compute_profitability(df: pd.DataFrame) -> pd.DataFrame:
    df = _ensure_columns(df, ["net_income", "operating_income", "revenue",
                              "total_assets", "shareholders_equity",
                              "operating_cash_flow"])
    df["net_margin"] = safe_div(df["net_income"], df["revenue"])
    df["operating_margin"] = safe_div(df["operating_income"], df["revenue"])
    df["return_on_assets"] = safe_div(df["net_income"], df["total_assets"])
    df["return_on_equity"] = safe_div(df["net_income"], df["shareholders_equity"])
    df["cash_flow_margin"] = safe_div(df["operating_cash_flow"], df["revenue"])
    return df


def _yoy_growth(s: pd.Series) -> pd.Series:
    """Year-over-year growth assuming the series is already sorted by year."""
    prev = s.shift(1)
    return safe_div(s - prev, prev.abs())


def compute_growth(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["ticker", "fiscal_year"]).copy()
    for col, out in [
        ("revenue", "revenue_growth"),
        ("net_income", "net_income_growth"),
        ("operating_income", "operating_income_growth"),
        ("operating_cash_flow", "operating_cash_flow_growth"),
        ("total_debt", "debt_growth"),
    ]:
        if col not in df.columns:
            df[out] = np.nan
            continue
        df[out] = df.groupby("ticker", group_keys=False)[col].apply(_yoy_growth)

    # Margin deterioration: previous margin minus current margin (positive ==
    # margin shrinking == riskier).
    df["operating_margin_prev"] = df.groupby("ticker", group_keys=False)[
        "operating_margin"
    ].shift(1)
    df["margin_deterioration"] = df["operating_margin_prev"] - df["operating_margin"]
    df = df.drop(columns=["operating_margin_prev"])

    # Boolean / flag features (stored as float so they can be averaged easily).
    df["negative_ocf_flag"] = (df.get("operating_cash_flow", pd.Series(np.nan)) < 0).astype("float64")
    df.loc[df.get("operating_cash_flow", pd.Series(np.nan)).isna(), "negative_ocf_flag"] = np.nan

    df["cash_burn_flag"] = ((df.get("operating_cash_flow", pd.Series(np.nan)) < 0) &
                            (df.get("cash", pd.Series(np.nan)) < df.get("cash", pd.Series(np.nan)).groupby(df["ticker"]).shift(1))
                            ).astype("float64")

    # Consecutive revenue decline.
    df["rev_decline"] = (df["revenue_growth"] < 0).astype("float64")
    df["consecutive_revenue_decline_flag"] = (
        df.groupby("ticker", group_keys=False)["rev_decline"]
        .rolling(window=2, min_periods=2)
        .sum()
        .reset_index(level=0, drop=True)
        >= 2
    ).astype("float64")
    df = df.drop(columns=["rev_decline"])
    return df


def compute_all_ratios(panel: pd.DataFrame) -> pd.DataFrame:
    if panel.empty:
        return panel
    missing = [c for c in _REQUIRED if c not in panel.columns]
    if missing:
        _LOG.warning("Panel is missing canonical columns: %s (will be treated as NaN)", missing)
    df = compute_solvency(panel)
    df = compute_liquidity(df)
    df = compute_profitability(df)
    df = compute_growth(df)
    return df


def main() -> int:
    panel_path = artifact("panel_parquet")
    if not panel_path.is_file():
        _LOG.error("Panel parquet not found: %s. Run scripts/build_panel_dataset.py first.", panel_path)
        return 1
    panel = pd.read_parquet(panel_path)
    ratios = compute_all_ratios(panel)
    out = artifact("ratios_parquet")
    ratios.to_parquet(out, index=False)
    _LOG.info("Wrote ratios: %s (%d rows)", out, len(ratios))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
