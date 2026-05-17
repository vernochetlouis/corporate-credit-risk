"""Stress-test scenarios.

Each scenario applies a multiplicative shock to one balance-sheet / P&L
field, optionally propagates the shock to derived fields (e.g. revenue shock
flowing through to net_income), and then re-runs the ratio engine and the
scoring engine on the stressed frame. We always operate on the LATEST
fiscal-year row per company so the dashboard remains responsive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from .config import artifact, get_logger, scoring_rules
from .ratios import compute_all_ratios
from .scoring import compute_risk_scores

_LOG = get_logger(__name__)


@dataclass(frozen=True)
class Scenario:
    name: str
    field: str
    multiplier: float
    propagate_to: tuple = ()
    label: str = ""
    # 'income_positive' (revenue/OCF) -> delta added to income targets.
    # 'income_negative' (interest_expense, taxes) -> delta SUBTRACTED from
    # income targets, because the shocked field is itself a deduction.
    kind: str = "income_positive"

    @property
    def display(self) -> str:
        return f"{self.label or self.name} (x{self.multiplier:.2f})"


def default_scenarios() -> List[Scenario]:
    rules = scoring_rules().get("stress_scenarios", {})
    scenarios: List[Scenario] = []
    for key, cfg in rules.items():
        for mult in cfg.get("multipliers", []):
            scenarios.append(
                Scenario(
                    name=f"{key}_{mult:g}",
                    field=cfg["field"],
                    multiplier=float(mult),
                    propagate_to=tuple(cfg.get("propagate_to", [])),
                    label=cfg.get("label", key),
                    kind=str(cfg.get("kind", "income_positive")),
                )
            )
    return scenarios


def _apply_shock(df: pd.DataFrame, scenario: Scenario) -> pd.DataFrame:
    """Return a copy of ``df`` with the shock applied.

    The propagation sign depends on ``scenario.kind``:

    - ``income_positive`` (revenue, OCF): delta is added 1:1 to the
      propagation targets (a revenue drop reduces net_income by the
      same absolute amount, assuming a variable-cost structure).
    - ``income_negative`` (interest_expense): delta is SUBTRACTED from
      the propagation targets (a rise in interest expense reduces
      net_income by the same absolute amount).
    """
    out = df.copy()
    if scenario.field not in out.columns:
        _LOG.warning("Field %s not in frame; scenario %s skipped",
                     scenario.field, scenario.display)
        return out
    original = out[scenario.field].astype("float64")
    new_value = original * scenario.multiplier
    delta = new_value - original
    out[scenario.field] = new_value

    if scenario.kind == "income_negative":
        sign = -1.0
    elif scenario.kind == "income_positive":
        sign = +1.0
    else:
        raise ValueError(
            f"Unknown scenario.kind={scenario.kind!r} for field "
            f"{scenario.field}. Expected 'income_positive' or "
            f"'income_negative'."
        )
    for target in scenario.propagate_to:
        if target in out.columns:
            out[target] = out[target].astype("float64") + sign * delta
    return out


def latest_year_only(df: pd.DataFrame) -> pd.DataFrame:
    if "fiscal_year" not in df.columns:
        return df
    idx = df.groupby("ticker")["fiscal_year"].idxmax()
    return df.loc[idx].reset_index(drop=True)


def run_scenarios(
    panel: pd.DataFrame,
    scenarios: Iterable[Scenario] | None = None,
    *,
    base_scores: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Re-score every company under each scenario.

    To keep the baseline score directly comparable to the dashboard score,
    we accept a pre-scored ``base_scores`` frame (typically the
    `company_risk_scores.parquet` artifact, which already includes the
    anomaly enrichment). The shock is applied to the latest fiscal-year
    row of every company; the panel's other years remain untouched so
    YoY growth metrics stay meaningful.

    If ``base_scores`` is not provided, we recompute it via the ratios +
    scoring engine on the input ``panel`` (this path is used by the
    unit tests with synthetic input).
    """
    if panel.empty:
        return panel
    scenarios = list(scenarios) if scenarios is not None else default_scenarios()

    if base_scores is None:
        base_ratios = compute_all_ratios(panel)
        base_scored_full = compute_risk_scores(base_ratios)
    else:
        base_scored_full = base_scores

    latest_year_idx = base_scored_full.groupby("ticker")["fiscal_year"].idxmax()
    base_latest = base_scored_full.loc[latest_year_idx][
        ["ticker", "fiscal_year", "sector", "risk_score", "risk_band"]
    ].rename(columns={"risk_score": "risk_score_base", "risk_band": "risk_band_base"})

    # Carry forward the anomaly-related columns from the scored panel so
    # that the stressed re-scoring sees the same context as the dashboard
    # (we deliberately keep the unstressed z-scores: shocking a single
    # company should not shift its peers' relative position).
    anom_cols = [c for c in ("sector_zscore_aggregate", "isolation_forest_score",
                              "pca_1", "pca_2", "cluster", "anomaly_flag")
                 if c in base_scored_full.columns]
    panel_with_anom = panel.copy()
    if anom_cols:
        merge_keys = ["ticker", "fiscal_year"]
        panel_with_anom = panel_with_anom.merge(
            base_scored_full[merge_keys + anom_cols],
            on=merge_keys, how="left",
        )

    results: List[pd.DataFrame] = []
    for sc in scenarios:
        latest_idx_set = set(panel_with_anom.groupby("ticker")["fiscal_year"].idxmax())
        is_latest = panel_with_anom.index.isin(latest_idx_set)
        old_rows = panel_with_anom.loc[~is_latest]
        latest_rows = panel_with_anom.loc[is_latest].copy()
        latest_rows = _apply_shock(latest_rows, sc)
        shocked_panel = pd.concat([old_rows, latest_rows], ignore_index=True)
        shocked_panel = shocked_panel.sort_values(["ticker", "fiscal_year"]).reset_index(drop=True)
        shocked_ratios = compute_all_ratios(shocked_panel)
        shocked_scored = compute_risk_scores(shocked_ratios)
        sc_latest_idx = shocked_scored.groupby("ticker")["fiscal_year"].idxmax()
        shocked_latest_scored = shocked_scored.loc[sc_latest_idx][
            ["ticker", "fiscal_year", "risk_score", "risk_band"]
        ].rename(
            columns={"risk_score": "risk_score_stressed", "risk_band": "risk_band_stressed"}
        )
        merged = base_latest.merge(shocked_latest_scored, on=["ticker", "fiscal_year"], how="inner")
        merged["scenario"] = sc.display
        merged["scenario_name"] = sc.name
        merged["scenario_field"] = sc.field
        merged["scenario_multiplier"] = sc.multiplier
        merged["scenario_kind"] = sc.kind
        merged["delta_score"] = merged["risk_score_stressed"] - merged["risk_score_base"]
        merged["band_changed"] = merged["risk_band_base"] != merged["risk_band_stressed"]
        results.append(merged)

    if not results:
        return pd.DataFrame()
    out = pd.concat(results, ignore_index=True)
    return out


def custom_scenario(
    panel: pd.DataFrame,
    field: str,
    multiplier: float,
    propagate_to: List[str] | None = None,
    kind: str = "income_positive",
    *,
    base_scores: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Helper used by the Streamlit page to build an ad-hoc scenario."""
    sc = Scenario(
        name=f"custom_{field}_{multiplier:g}",
        field=field,
        multiplier=multiplier,
        propagate_to=tuple(propagate_to or []),
        label=f"Custom {field}",
        kind=kind,
    )
    return run_scenarios(panel, [sc], base_scores=base_scores)


def main() -> int:
    panel_path = artifact("panel_parquet")
    scores_path = artifact("risk_scores_parquet")
    if not panel_path.is_file():
        _LOG.error("Panel parquet not found: %s. Run scripts/build_panel_dataset.py first.", panel_path)
        return 1
    if not scores_path.is_file():
        _LOG.error("Scored panel not found: %s. Run corporate_risk.feature_engineering first.", scores_path)
        return 1
    panel = pd.read_parquet(panel_path)
    base_scores = pd.read_parquet(scores_path)
    results = run_scenarios(panel, base_scores=base_scores)
    out = artifact("stress_parquet")
    results.to_parquet(out, index=False)
    _LOG.info("Wrote stress results: %s (%d rows)", out, len(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
