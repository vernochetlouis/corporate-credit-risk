"""Single-company drill-down page."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from corporate_risk.config import artifact  # noqa: E402
from corporate_risk.explainability import (  # noqa: E402
    block_contributions,
    narrative,
    top_drivers,
    RATIO_LABELS,
)
from corporate_risk.plotting import (  # noqa: E402
    block_contributions_chart,
    company_timeline,
    pca_scatter,
)

st.set_page_config(page_title="Company Risk Profile", layout="wide")
st.title("Company Risk Profile")


@st.cache_data(show_spinner=False)
def load_scores() -> pd.DataFrame | None:
    p = artifact("risk_scores_parquet", create=False)
    return pd.read_parquet(p) if p.is_file() else None


df = load_scores()
if df is None or df.empty:
    st.warning("Scored data not available. Run the pipeline first.")
    st.stop()

tickers = sorted(df["ticker"].unique().tolist())
ticker = st.selectbox("Select a company", tickers)

company = df[df["ticker"] == ticker].sort_values("fiscal_year")
if company.empty:
    st.info("No data for this ticker.")
    st.stop()

latest = company.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Risk score", f"{latest['risk_score']:.1f}/100")
c2.metric("Risk band", str(latest.get("risk_band", "?")))
c3.metric("Sector", str(latest.get("sector", "?")))
c4.metric("Latest FY", int(latest["fiscal_year"]))

st.info(narrative(latest))

tab_score, tab_ratios, tab_peers = st.tabs(["Score & drivers", "Ratios & financials", "Peer comparison"])

with tab_score:
    col_left, col_right = st.columns([2, 3])
    with col_left:
        st.subheader("Block contributions")
        contrib = block_contributions(latest)
        st.dataframe(contrib, use_container_width=True, hide_index=True)
    with col_right:
        st.plotly_chart(block_contributions_chart(contrib), use_container_width=True)
    st.subheader("Score over time")
    st.plotly_chart(company_timeline(df, ticker), use_container_width=True)
    drivers = top_drivers(latest, n=5)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Top aggravating factors**")
        if drivers["aggravating"]:
            st.dataframe(pd.DataFrame(drivers["aggravating"]), use_container_width=True, hide_index=True)
        else:
            st.write("None")
    with col2:
        st.markdown("**Top reassuring factors**")
        if drivers["reassuring"]:
            st.dataframe(pd.DataFrame(drivers["reassuring"]), use_container_width=True, hide_index=True)
        else:
            st.write("None")

with tab_ratios:
    keep = [c for c in [
        "fiscal_year", "revenue", "total_assets", "total_debt",
        "shareholders_equity", "net_income", "operating_income",
        "operating_cash_flow", "cash", "interest_expense",
        "current_ratio", "debt_to_assets", "debt_to_equity",
        "interest_coverage", "ocf_to_debt", "net_margin",
        "operating_margin", "return_on_assets", "return_on_equity",
        "revenue_growth", "debt_growth",
    ] if c in company.columns]
    st.dataframe(company[keep], use_container_width=True, hide_index=True)

    # Time-series chart of selected ratios.
    ratios_to_plot = st.multiselect(
        "Plot ratios over time",
        options=[c for c in [
            "debt_to_assets", "current_ratio", "net_margin", "interest_coverage",
            "ocf_to_debt", "revenue_growth",
        ] if c in company.columns],
        default=[c for c in ["debt_to_assets", "current_ratio", "net_margin"] if c in company.columns],
        format_func=lambda c: RATIO_LABELS.get(c, c),
    )
    if ratios_to_plot:
        ts = company[["fiscal_year"] + ratios_to_plot].melt(
            id_vars="fiscal_year", var_name="ratio", value_name="value"
        )
        st.line_chart(ts, x="fiscal_year", y="value", color="ratio")

with tab_peers:
    sector = latest["sector"]
    year = int(latest["fiscal_year"])
    peers = df[(df["sector"] == sector) & (df["fiscal_year"] == year)]
    st.subheader(f"Peers - sector: {sector} - FY {year}")
    cols_peers = [c for c in ["ticker", "company_name", "risk_score", "risk_band",
                              "debt_to_assets", "current_ratio", "net_margin",
                              "interest_coverage"] if c in peers.columns]
    st.dataframe(peers[cols_peers].sort_values("risk_score", ascending=False),
                 use_container_width=True, hide_index=True)

    if {"pca_1", "pca_2"}.issubset(df.columns):
        st.subheader("PCA projection (latest year)")
        st.plotly_chart(pca_scatter(df[df["fiscal_year"] == year]), use_container_width=True)
