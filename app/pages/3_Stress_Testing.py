"""Stress testing page."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from corporate_risk.config import artifact  # noqa: E402
from corporate_risk.plotting import stress_delta_bar  # noqa: E402
from corporate_risk.stress_testing import custom_scenario, run_scenarios, default_scenarios  # noqa: E402

st.set_page_config(page_title="Stress Testing", layout="wide")
st.title("Stress Testing")


@st.cache_data(show_spinner=False)
def load_panel() -> pd.DataFrame | None:
    p = artifact("panel_parquet", create=False)
    return pd.read_parquet(p) if p.is_file() else None


@st.cache_data(show_spinner=False)
def load_scores() -> pd.DataFrame | None:
    p = artifact("risk_scores_parquet", create=False)
    return pd.read_parquet(p) if p.is_file() else None


@st.cache_data(show_spinner=False)
def load_default_results() -> pd.DataFrame | None:
    p = artifact("stress_parquet", create=False)
    return pd.read_parquet(p) if p.is_file() else None


panel = load_panel()
base_scores = load_scores()
if panel is None or panel.empty or base_scores is None or base_scores.empty:
    st.warning("Panel / scored data not available. Run the pipeline first.")
    st.stop()

tab_default, tab_custom = st.tabs(["Predefined scenarios", "Custom scenario"])

with tab_default:
    st.markdown(
        "Predefined stress scenarios are configured in "
        "`config/scoring_rules.yml` under `stress_scenarios`. "
        "Each multiplier is applied to the LATEST fiscal-year row per company."
    )
    results = load_default_results()
    if results is None or results.empty:
        with st.spinner("Running default scenarios..."):
            results = run_scenarios(panel, base_scores=base_scores)
    scenarios = sorted(results["scenario"].unique().tolist())
    sel_sc = st.selectbox("Scenario", scenarios)
    sub = results[results["scenario"] == sel_sc].copy()

    c1, c2, c3 = st.columns(3)
    c1.metric("Mean Δ score", f"{sub['delta_score'].mean():+.2f}")
    c2.metric("Worst Δ score", f"{sub['delta_score'].max():+.2f}")
    c3.metric("Companies crossing a band", int(sub['band_changed'].sum()))

    st.plotly_chart(stress_delta_bar(results, sel_sc), use_container_width=True)
    cols_show = [c for c in [
        "ticker", "sector", "fiscal_year", "risk_score_base", "risk_band_base",
        "risk_score_stressed", "risk_band_stressed", "delta_score", "band_changed",
    ] if c in sub.columns]
    st.dataframe(sub[cols_show].sort_values("delta_score", ascending=False),
                 use_container_width=True, hide_index=True)

with tab_custom:
    st.markdown("Build your own one-off scenario:")
    field = st.selectbox(
        "Field to shock",
        ["revenue", "interest_expense", "operating_cash_flow", "total_debt", "cash"],
    )
    mult = st.slider("Multiplier", 0.1, 2.0, 0.8, step=0.05)
    kind = "income_negative" if field == "interest_expense" else "income_positive"
    st.caption(f"Propagation kind: **{kind}** (auto-set from the chosen field).")
    propagate_default = ["net_income", "operating_income"] if field == "revenue" else ["net_income"] if field == "interest_expense" else []
    propagate = st.multiselect(
        "Propagate the absolute shock to:",
        ["net_income", "operating_income"],
        default=propagate_default,
    )
    if st.button("Run custom scenario", type="primary"):
        results = custom_scenario(
            panel, field=field, multiplier=mult,
            propagate_to=propagate, kind=kind,
            base_scores=base_scores,
        )
        if results.empty:
            st.warning("No results.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Mean Δ score", f"{results['delta_score'].mean():+.2f}")
            c2.metric("Worst Δ score", f"{results['delta_score'].max():+.2f}")
            c3.metric("Band crossings", int(results['band_changed'].sum()))
            st.dataframe(
                results.sort_values("delta_score", ascending=False),
                use_container_width=True, hide_index=True,
            )
