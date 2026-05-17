"""Translate scoring outputs into business-friendly explanations."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .config import scoring_rules

# Friendly labels for ratios, used in dashboard tooltips and explainability.
RATIO_LABELS: Dict[str, str] = {
    "debt_to_assets": "Debt / Assets",
    "liabilities_to_assets": "Liabilities / Assets",
    "debt_to_equity": "Debt / Equity",
    "net_debt_to_assets": "Net Debt / Assets",
    "interest_coverage": "Interest Coverage (EBIT / Interest)",
    "ocf_to_debt": "Operating Cash-Flow / Debt",
    "current_ratio": "Current Ratio",
    "cash_to_assets": "Cash / Assets",
    "working_capital_to_assets": "Working Capital / Assets",
    "ocf_to_current_liabilities": "OCF / Current Liabilities",
    "net_margin": "Net Margin",
    "operating_margin": "Operating Margin",
    "return_on_assets": "Return on Assets",
    "return_on_equity": "Return on Equity",
    "cash_flow_margin": "Cash-Flow Margin",
    "revenue_growth": "Revenue Growth (YoY)",
    "net_income_growth": "Net Income Growth (YoY)",
    "debt_growth": "Debt Growth (YoY)",
    "margin_deterioration": "Operating-Margin Deterioration",
    "negative_ocf_flag": "Negative Operating Cash-Flow",
    "sector_zscore_aggregate": "Aggregate Sector z-score",
    "isolation_forest_score": "Isolation Forest Anomaly Score",
}


def _component_to_block_map() -> Dict[str, str]:
    rules = scoring_rules()
    out: Dict[str, str] = {}
    for block_name, block_cfg in rules["blocks"].items():
        for comp_name in block_cfg.get("components", {}):
            out[comp_name] = block_name
    return out


def top_drivers(
    scored_row: pd.Series,
    *,
    n: int = 5,
) -> Dict[str, List[Dict[str, float]]]:
    """Return the top-N aggravating and reassuring sub-scores for one row.

    "Aggravating" = sub-score above 50 (riskier than neutral).
    "Reassuring" = sub-score below 50.
    """
    block_map = _component_to_block_map()
    items: List[Dict[str, float]] = []
    for col in scored_row.index:
        if not col.startswith("score_"):
            continue
        sub = scored_row[col]
        if pd.isna(sub):
            continue
        component = col.removeprefix("score_")
        items.append(
            {
                "component": component,
                "label": RATIO_LABELS.get(component, component),
                "block": block_map.get(component, ""),
                "sub_score": float(sub),
                "raw_value": float(scored_row.get(component, float("nan"))),
                "delta_from_neutral": float(sub) - 50.0,
            }
        )
    if not items:
        return {"aggravating": [], "reassuring": []}
    items_sorted = sorted(items, key=lambda d: d["sub_score"], reverse=True)
    aggravating = [d for d in items_sorted if d["delta_from_neutral"] > 0][:n]
    reassuring = sorted(items_sorted, key=lambda d: d["sub_score"])[:n]
    reassuring = [d for d in reassuring if d["delta_from_neutral"] < 0]
    return {"aggravating": aggravating, "reassuring": reassuring}


def block_contributions(scored_row: pd.Series) -> pd.DataFrame:
    cols = [c for c in scored_row.index if c.startswith("contrib_")]
    if not cols:
        return pd.DataFrame()
    rules = scoring_rules()
    rows = []
    for c in cols:
        block = c.removeprefix("contrib_")
        rows.append(
            {
                "block": block,
                "block_label": block.capitalize(),
                "contribution_points": float(scored_row.get(c, float("nan"))),
                "block_weight": float(rules["blocks"].get(block, {}).get("weight", float("nan"))),
                "block_score": float(scored_row.get(f"block_{block}", float("nan"))),
            }
        )
    return pd.DataFrame(rows).sort_values("contribution_points", ascending=False).reset_index(drop=True)


def narrative(row: pd.Series) -> str:
    """One-paragraph business narrative for a single scored company-year."""
    ticker = row.get("ticker", "?")
    fy = row.get("fiscal_year", "?")
    score = row.get("risk_score", float("nan"))
    band = row.get("risk_band", "Unknown")
    sector = row.get("sector", "Unknown")
    drivers = top_drivers(row, n=3)
    aggravating = ", ".join(d["label"] for d in drivers["aggravating"]) or "no significant risk drivers"
    reassuring = ", ".join(d["label"] for d in drivers["reassuring"]) or "no major positive offsets"
    return (
        f"As of fiscal year {fy}, {ticker} ({sector}) has a risk score of "
        f"{score:.1f}/100 ({band}). The main risk drivers are: {aggravating}. "
        f"Mitigating factors: {reassuring}."
    )
