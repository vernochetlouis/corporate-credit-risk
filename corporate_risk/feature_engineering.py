"""High-level orchestration of feature engineering.

This module pulls everything together: raw panel -> ratios -> peer z-scores
-> PCA / clustering / anomaly -> risk scoring -> stress testing.

It is used both by the CLI scripts (``scripts/build_panel_dataset.py`` calls
:func:`build_full_dataset` after the panel is on disk) and by the Streamlit
dashboard at startup.
"""

from __future__ import annotations

import pandas as pd

from .anomaly import compute_peer_zscores, fit_pca_clusters_anomaly
from .config import artifact, get_logger
from .ratios import compute_all_ratios
from .scoring import compute_risk_scores

_LOG = get_logger(__name__)


def build_full_dataset(panel: pd.DataFrame) -> pd.DataFrame:
    if panel.empty:
        return panel
    _LOG.info("Computing ratios on %d rows...", len(panel))
    ratios = compute_all_ratios(panel)

    _LOG.info("Computing peer z-scores...")
    with_z = compute_peer_zscores(ratios)

    _LOG.info("Fitting PCA / clusters / Isolation Forest...")
    enriched, info = fit_pca_clusters_anomaly(with_z)
    for k, v in info.items():
        _LOG.info("  %s: %s", k, v)

    _LOG.info("Computing risk scores...")
    scored = compute_risk_scores(enriched)
    return scored


def main() -> int:
    panel_path = artifact("panel_parquet")
    if not panel_path.is_file():
        _LOG.error("Panel parquet not found: %s. Run scripts/build_panel_dataset.py first.", panel_path)
        return 1
    panel = pd.read_parquet(panel_path)
    full = build_full_dataset(panel)

    # Persist downstream artifacts.
    ratios = compute_all_ratios(panel)
    ratios.to_parquet(artifact("ratios_parquet"), index=False)

    full.to_parquet(artifact("risk_scores_parquet"), index=False)

    # Anomaly view: a slimmer table with PCA / cluster info for the dashboard.
    anom_cols = [c for c in full.columns
                 if c in {"ticker", "company_name", "sector", "industry", "fiscal_year",
                          "pca_1", "pca_2", "cluster",
                          "isolation_forest_score", "anomaly_flag",
                          "risk_score", "risk_band"}]
    full[anom_cols].to_parquet(artifact("anomaly_parquet"), index=False)
    _LOG.info("Pipeline complete. Wrote 3 parquet artefacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
