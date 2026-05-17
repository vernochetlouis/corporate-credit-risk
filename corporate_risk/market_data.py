"""Optional market-data helper (yfinance).

This module is purely optional: the MVP does not require it. We expose two
helpers used by the dashboard if the user wants to overlay price information.
"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd

from .config import get_logger

_LOG = get_logger(__name__)


def fetch_prices(tickers: List[str], period: str = "5y") -> Optional[pd.DataFrame]:
    """Download adjusted close prices for ``tickers`` via yfinance.

    Returns ``None`` if yfinance is unavailable or the network is down. The
    caller should treat market data as best-effort: it never blocks scoring.
    """
    try:
        import yfinance as yf
    except ImportError:
        _LOG.warning("yfinance not installed; skipping market data fetch.")
        return None
    try:
        df = yf.download(tickers, period=period, interval="1d", auto_adjust=True, progress=False)
    except Exception as exc:
        _LOG.warning("yfinance download failed: %s", exc)
        return None
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df = df["Close"]
    df = df.reset_index().rename(columns={"Date": "date"})
    return df
