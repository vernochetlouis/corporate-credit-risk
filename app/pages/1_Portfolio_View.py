"""Portfolio overview page."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from corporate_risk.config import artifact  # noqa: E402
from corporate_risk.plotting import (  # noqa: E402
    portfolio_score_distribution,
    sector_heatmap,
    top_n_bar,
)

st.set_page_config(page_title="Portfolio View", layout="wide")
st.title("Portfolio View")


@st.cache_data(show_spinner=False)
def load_scores() -> pd.DataFrame | None:
    p = artifact("risk_scores_parquet", create=False)
    return pd.read_parquet(p) if p.is_file() else None


df = load_scores()
if df is None or df.empty:
    st.warning("Scored data not available. Run the pipeline first.")
    st.stop()

sectors = sorted(df["sector"].dropna().unique().tolist())
years = sorted(df["fiscal_year"].dropna().astype(int).unique().tolist())
latest_year = max(years)

with st.sidebar:
    st.header("Filters")
    year = st.selectbox("Fiscal year", years, index=years.index(latest_year))
    sel_sectors = st.multiselect("Sectors", sectors, default=sectors)
    band_options = ["Low", "Moderate", "Elevated", "High", "Critical", "Unknown"]
    sel_bands = st.multiselect("Risk band", band_options, default=band_options)

sub = df[
    (df["fiscal_year"] == year)
    & (df["sector"].isin(sel_sectors))
    & (df["risk_band"].isin(sel_bands))
]

if sub.empty:
    st.info("No companies match the current filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Companies", int(sub["ticker"].nunique()))
c2.metric("Mean score", f"{sub['risk_score'].mean():.1f}")
c3.metric("Max score", f"{sub['risk_score'].max():.1f}")
c4.metric("High + Critical", int(((sub['risk_band'] == 'High') | (sub['risk_band'] == 'Critical')).sum()))

tab_overview, tab_top, tab_heat = st.tabs(["Distribution", "Top / Bottom", "Sector heatmap"])

with tab_overview:
    st.plotly_chart(portfolio_score_distribution(sub), use_container_width=True)
    st.subheader("Risk band counts")
    band_counts = sub["risk_band"].value_counts().reindex(band_options).fillna(0).astype(int)
    st.bar_chart(band_counts)

with tab_top:
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(top_n_bar(sub, n=10, ascending=False), use_container_width=True)
    with col_b:
        st.plotly_chart(top_n_bar(sub, n=10, ascending=True), use_container_width=True)
    st.subheader("Full table")
    cols = [c for c in ["ticker", "company_name", "sector", "industry",
                        "fiscal_year", "risk_score", "risk_band", "risk_action"]
            if c in sub.columns]
    st.dataframe(sub[cols].sort_values("risk_score", ascending=False), use_container_width=True)

with tab_heat:
    st.plotly_chart(sector_heatmap(df[df["sector"].isin(sel_sectors)]), use_container_width=True)
