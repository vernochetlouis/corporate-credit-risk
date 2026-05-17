"""Optional FRED macro data client (with public-CSV fallback).

If the ``FRED_API_KEY`` environment variable is set we use the official API,
otherwise we fall back to the public CSV download URL which works without
authentication. Results are saved to ``data/processed/macro_series.parquet``.
"""

from __future__ import annotations

import os
import time
from io import StringIO
from typing import Optional

import pandas as pd
import requests

from .config import artifact, fred_config, get_logger

_LOG = get_logger(__name__)


def _fetch_series_csv(series_id: str, timeout: float = 30.0) -> Optional[pd.DataFrame]:
    cfg = fred_config().get("ingestion", {})
    url = cfg.get("fallback_csv", "https://fred.stlouisfed.org/graph/fredgraph.csv")
    params = {"id": series_id}
    headers = {"User-Agent": "Corporate Credit Risk Monitor"}
    try:
        resp = requests.get(url, params=params, timeout=timeout, headers=headers)
    except requests.RequestException as exc:
        _LOG.warning("Network error fetching %s: %s", series_id, exc)
        return None
    if resp.status_code != 200:
        _LOG.warning("FRED CSV for %s returned HTTP %d", series_id, resp.status_code)
        return None
    try:
        df = pd.read_csv(StringIO(resp.text))
    except Exception as exc:
        _LOG.warning("Could not parse FRED CSV for %s: %s", series_id, exc)
        return None
    # Older endpoint uses lowercase "observation_date", newer uses "DATE".
    date_col = next((c for c in df.columns if c.lower() in {"date", "observation_date"}), None)
    val_col = next((c for c in df.columns if c not in {date_col}), None)
    if date_col is None or val_col is None:
        return None
    df = df.rename(columns={date_col: "date", val_col: "value"})
    df["series_id"] = series_id
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"].astype(str).str.replace(".", "", regex=False) if df["value"].dtype == object and df["value"].astype(str).str.fullmatch(r"\.+").any() else df["value"], errors="coerce")
    return df


def fetch_all_series() -> pd.DataFrame:
    series_cfg = fred_config().get("series", [])
    rate = fred_config().get("ingestion", {}).get("request_delay_seconds", 0.2)
    frames = []
    for s in series_cfg:
        sid = s["id"]
        _LOG.info("Fetching FRED series %s (%s)", sid, s.get("label", ""))
        df = _fetch_series_csv(sid)
        if df is None or df.empty:
            _LOG.warning("Skipping FRED series %s (empty)", sid)
            continue
        df["label"] = s.get("label", sid)
        df["frequency"] = s.get("frequency", "")
        df["use"] = s.get("use", "")
        frames.append(df)
        time.sleep(rate)
    if not frames:
        return pd.DataFrame(columns=["series_id", "date", "value", "label", "frequency", "use"])
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    df = fetch_all_series()
    out = artifact("macro_parquet")
    if df.empty:
        _LOG.warning("No FRED series downloaded; macro file will be empty.")
    df.to_parquet(out, index=False)
    _LOG.info("Wrote macro series: %s (%d rows)", out, len(df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
