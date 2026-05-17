"""Plotly helpers used by the Streamlit dashboard.

We standardise on a colour scale so that "risk" looks like risk: green to red.
The helpers never read from disk; the caller passes already-prepared frames.
"""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


RISK_COLOR_SCALE = "RdYlGn_r"  # reversed so high values are red

BAND_COLORS = {
    "Low": "#2ca02c",
    "Moderate": "#f1c40f",
    "Elevated": "#f39c12",
    "High": "#e67e22",
    "Critical": "#c0392b",
    "Unknown": "#888888",
}


def portfolio_score_distribution(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df,
        x="risk_score",
        color="risk_band",
        nbins=20,
        color_discrete_map=BAND_COLORS,
        title="Distribution of risk scores",
    )
    fig.update_layout(bargap=0.05, xaxis_title="Risk score (0-100)", yaxis_title="Companies")
    return fig


def sector_heatmap(df: pd.DataFrame) -> go.Figure:
    pivot = df.pivot_table(
        index="sector",
        columns="fiscal_year",
        values="risk_score",
        aggfunc="mean",
    )
    fig = px.imshow(
        pivot,
        color_continuous_scale=RISK_COLOR_SCALE,
        aspect="auto",
        title="Mean risk score by sector and fiscal year",
        labels=dict(color="Risk score"),
    )
    return fig


def top_n_bar(df: pd.DataFrame, n: int = 10, ascending: bool = False) -> go.Figure:
    top = df.sort_values("risk_score", ascending=ascending).head(n)
    fig = px.bar(
        top.iloc[::-1],
        x="risk_score",
        y="ticker",
        orientation="h",
        color="risk_band",
        color_discrete_map=BAND_COLORS,
        title=f"{'Lowest' if ascending else 'Highest'}-risk companies",
        hover_data=["company_name", "sector", "fiscal_year"],
    )
    fig.update_layout(yaxis_title="", xaxis_title="Risk score")
    return fig


def company_timeline(df: pd.DataFrame, ticker: str) -> go.Figure:
    sub = df[df["ticker"] == ticker].sort_values("fiscal_year")
    fig = px.line(
        sub,
        x="fiscal_year",
        y="risk_score",
        markers=True,
        title=f"{ticker} - risk score over time",
        labels={"fiscal_year": "Fiscal year", "risk_score": "Risk score"},
    )
    fig.update_yaxes(range=[0, 100])
    return fig


def block_contributions_chart(contrib: pd.DataFrame) -> go.Figure:
    if contrib.empty:
        return go.Figure()
    fig = px.bar(
        contrib,
        x="block_label",
        y="contribution_points",
        color="block_score",
        color_continuous_scale=RISK_COLOR_SCALE,
        text="contribution_points",
        title="Block contributions to the global risk score",
        labels={"contribution_points": "Points contributed", "block_label": ""},
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    return fig


def pca_scatter(df: pd.DataFrame) -> go.Figure:
    if not {"pca_1", "pca_2"}.issubset(df.columns):
        return go.Figure()
    fig = px.scatter(
        df,
        x="pca_1",
        y="pca_2",
        color="risk_band" if "risk_band" in df.columns else None,
        hover_data=[c for c in ["ticker", "fiscal_year", "sector"] if c in df.columns],
        color_discrete_map=BAND_COLORS,
        title="PCA projection of the financial profile",
    )
    return fig


def stress_delta_bar(df: pd.DataFrame, scenario: str, n: int = 15) -> go.Figure:
    sub = df[df["scenario"] == scenario].copy()
    sub = sub.sort_values("delta_score", ascending=False).head(n)
    fig = px.bar(
        sub.iloc[::-1],
        x="delta_score",
        y="ticker",
        orientation="h",
        color="band_changed",
        color_discrete_map={True: "#c0392b", False: "#888888"},
        title=f"Sensitivity to scenario: {scenario}",
        hover_data=[c for c in ["risk_score_base", "risk_score_stressed",
                                "risk_band_base", "risk_band_stressed"]
                    if c in sub.columns],
    )
    fig.update_layout(xaxis_title="Delta score (stressed - base)", yaxis_title="")
    return fig
