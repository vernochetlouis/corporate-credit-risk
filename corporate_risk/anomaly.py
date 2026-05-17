"""Peer comparison, dimensionality reduction, clustering and anomaly detection.

We work on a feature matrix derived from the ratio panel. NaNs are imputed
with the per-sector median (peer-anchored imputation) so that the projection
stays meaningful even when a single year is sparse.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .config import artifact, get_logger

_LOG = get_logger(__name__)


# Features used for peer comparison / anomaly detection. Keeping a fixed list
# makes the projection stable from one run to the next.
DEFAULT_FEATURES: List[str] = [
    "debt_to_assets",
    "liabilities_to_assets",
    "interest_coverage",
    "ocf_to_debt",
    "current_ratio",
    "cash_to_assets",
    "working_capital_to_assets",
    "net_margin",
    "operating_margin",
    "return_on_assets",
    "cash_flow_margin",
    "revenue_growth",
    "debt_growth",
]


def _impute_by_sector(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    """Fill NaNs with the per-sector median; fall back to the global median."""
    out = df[features].copy()
    if "sector" in df.columns:
        sector_med = df.groupby("sector")[features].transform("median")
        out = out.where(~out.isna(), sector_med)
    global_med = out.median(numeric_only=True)
    out = out.fillna(global_med)
    # If a feature is entirely NaN for the whole panel, fill with 0.
    out = out.fillna(0.0)
    return out


def compute_peer_zscores(
    df: pd.DataFrame, features: Optional[List[str]] = None
) -> pd.DataFrame:
    """Append ``z_<feature>`` columns standardised within (sector, fiscal_year)."""
    if df.empty:
        return df
    features = features or [f for f in DEFAULT_FEATURES if f in df.columns]
    out = df.copy()
    group_cols = [c for c in ["sector", "fiscal_year"] if c in df.columns]
    for f in features:
        grp = out.groupby(group_cols, dropna=False)[f]
        mean = grp.transform("mean")
        std = grp.transform("std")
        z = (out[f] - mean) / std.replace(0, np.nan)
        out[f"z_{f}"] = z
    # An aggregate z-score: average over features where higher = worse.
    # For "lower is better" features (margins, coverage, ratios) we flip sign.
    higher_is_worse = {
        "debt_to_assets", "liabilities_to_assets", "debt_growth",
    }
    aggregated = []
    for f in features:
        col = f"z_{f}"
        if col not in out:
            continue
        sign = 1.0 if f in higher_is_worse else -1.0
        aggregated.append(sign * out[col])
    if aggregated:
        out["sector_zscore_aggregate"] = pd.concat(aggregated, axis=1).mean(axis=1)
    else:
        out["sector_zscore_aggregate"] = np.nan
    return out


def fit_pca_clusters_anomaly(
    df: pd.DataFrame,
    *,
    features: Optional[List[str]] = None,
    n_pca: int = 2,
    n_clusters: int = 5,
    contamination: float = 0.10,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, dict]:
    """Run PCA, KMeans and IsolationForest on the panel.

    The function is robust to tiny panels: PCA component count, KMeans
    cluster count and IsolationForest contamination are all capped by the
    number of samples available. On panels with fewer than two rows we
    return the input frame with NaN columns instead of crashing.
    """
    if df.empty:
        return df, {}
    features = features or [f for f in DEFAULT_FEATURES if f in df.columns]
    X = _impute_by_sector(df, features).to_numpy(dtype="float64")
    n_samples, n_features = X.shape
    if n_samples < 2 or n_features < 1:
        out = df.copy()
        for i in range(n_pca):
            out[f"pca_{i + 1}"] = float("nan")
        out["cluster"] = -1
        out["isolation_forest_score"] = float("nan")
        out["anomaly_flag"] = 0
        return out, {"reason": "n_samples<2"}

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)

    effective_pca = max(1, min(n_pca, n_samples, n_features))
    pca = PCA(n_components=effective_pca, random_state=random_state)
    X_pca = pca.fit_transform(X_std)

    effective_clusters = max(1, min(n_clusters, n_samples))
    if effective_clusters == 1:
        cluster_labels = pd.Series([0] * n_samples).to_numpy()
    else:
        kmeans = KMeans(
            n_clusters=effective_clusters,
            n_init=10,
            random_state=random_state,
        )
        cluster_labels = kmeans.fit_predict(X_std)

    # IsolationForest requires contamination in (0, 0.5]; cap it so the
    # estimator does not raise on tiny panels.
    effective_contamination = min(max(contamination, 1.0 / max(n_samples, 4)), 0.5)
    iso = IsolationForest(
        n_estimators=200,
        contamination=effective_contamination,
        random_state=random_state,
    )
    iso.fit(X_std)
    # decision_function: higher = more normal. We invert so that higher = more anomalous.
    iso_score = -iso.decision_function(X_std)
    is_anomaly = (iso.predict(X_std) == -1).astype(int)

    out = df.copy()
    for i in range(X_pca.shape[1]):
        out[f"pca_{i + 1}"] = X_pca[:, i]
    out["cluster"] = cluster_labels
    out["isolation_forest_score"] = iso_score
    out["anomaly_flag"] = is_anomaly

    info = {
        "features": features,
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "cluster_sizes": pd.Series(cluster_labels).value_counts().to_dict(),
        "n_anomalies": int(is_anomaly.sum()),
        "contamination": effective_contamination,
        "n_samples": n_samples,
    }
    return out, info


def main() -> int:
    ratios_path = artifact("ratios_parquet")
    if not ratios_path.is_file():
        _LOG.error("Ratios parquet not found: %s. Run corporate_risk.ratios first.", ratios_path)
        return 1
    ratios = pd.read_parquet(ratios_path)
    with_z = compute_peer_zscores(ratios)
    enriched, info = fit_pca_clusters_anomaly(with_z)
    out = artifact("anomaly_parquet")
    enriched.to_parquet(out, index=False)
    _LOG.info("Wrote anomaly outputs: %s (%d rows)", out, len(enriched))
    _LOG.info("PCA explained variance: %s", info.get("pca_explained_variance"))
    _LOG.info("Cluster sizes: %s", info.get("cluster_sizes"))
    _LOG.info("Number of anomalies flagged: %s", info.get("n_anomalies"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
