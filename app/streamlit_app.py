"""Streamlit entry point for the corporate credit risk monitor.

Run from the project root:

    python -m streamlit run app/streamlit_app.py

The pages under ``app/pages/`` are auto-discovered by Streamlit's multi-page
mechanism. This main file simply provides the landing page.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Make the project root importable when Streamlit re-executes the script from cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from corporate_risk.config import artifact, project_root  # noqa: E402

st.set_page_config(
    page_title="Corporate Credit Risk Monitor",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_scores():
    import pandas as pd
    p = artifact("risk_scores_parquet", create=False)
    if not p.is_file():
        return None
    return pd.read_parquet(p)


def main() -> None:
    st.title("Corporate credit risk monitor")
    st.markdown(
        """
        **Local platform for monitoring corporate credit risk** based on public
        SEC EDGAR XBRL data. Use the pages on the left to:

        - **Portfolio View** - inspect the full universe, filter by sector,
          rank by risk score, see top alerts.
        - **Company Risk Profile** - drill down into one company: ratios,
          score evolution, peer comparison, score drivers.
        - **Stress Testing** - apply revenue / interest / OCF shocks and see
          which counterparties cross a risk band.
        """
    )

    df = load_scores()
    if df is None:
        st.warning(
            "No scored data found yet. Run the pipeline:\n\n"
            "```\npython scripts/download_sec_data.py\n"
            "python scripts/build_panel_dataset.py\n"
            "python -m corporate_risk.feature_engineering\n"
            "python -m corporate_risk.stress_testing\n```"
        )
        st.stop()

    latest_year = int(df["fiscal_year"].max())
    latest = df[df["fiscal_year"] == latest_year]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Companies", int(latest["ticker"].nunique()))
    col2.metric("Latest fiscal year", latest_year)
    col3.metric("Mean risk score", f"{latest['risk_score'].mean():.1f}")
    high_n = int(((latest["risk_band"] == "High") | (latest["risk_band"] == "Critical")).sum())
    col4.metric("High / Critical companies", high_n)

    st.divider()
    st.subheader("Sector breakdown (latest year)")
    by_sector = (
        latest.groupby("sector")["risk_score"]
        .agg(["count", "mean", "max"])
        .rename(columns={"count": "n", "mean": "avg score", "max": "max score"})
        .sort_values("avg score", ascending=False)
    )
    st.dataframe(by_sector, use_container_width=True)

    st.caption(
        f"Project root: `{project_root()}`. All paths are resolved relative to "
        f"this root; no personal absolute path is hard-coded."
    )


if __name__ == "__main__":
    main()
