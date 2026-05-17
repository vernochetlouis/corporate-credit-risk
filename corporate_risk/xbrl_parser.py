"""Extract canonical annual financial fields from SEC Company Facts JSON.

The Company Facts payload looks like::

    {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [{"end": "...", "val": ..., "fy": ..., "fp": "FY", ...}, ...]}}}}}

For every canonical field declared in ``config/xbrl_concepts.yml`` we iterate
the candidate tags in order of preference and pick the first one that yields a
usable annual ("fp == FY") observation. Quarterly entries and non-USD entries
are ignored.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from .config import get_logger, xbrl_concepts

_LOG = get_logger(__name__)


def _select_annual_observations(
    fact_block: Dict[str, Any], units_pref: List[str]
) -> Dict[int, float]:
    """Pick annual ('FY') observations from one tag's units block.

    Returns {fiscal_year: value}. If the same fiscal year appears twice (e.g.
    restated filings) we keep the one with the latest ``filed`` date so the
    most recent restatement wins.
    """
    units = fact_block.get("units", {})
    chosen_unit = None
    for unit in units_pref:
        if unit in units:
            chosen_unit = unit
            break
    if not chosen_unit:
        return {}
    # observations is a list of dicts with keys: end, val, fy, fp, form, filed
    obs_by_fy: Dict[int, Dict[str, Any]] = {}
    for obs in units[chosen_unit]:
        if obs.get("fp") != "FY":
            continue
        fy = obs.get("fy")
        if fy is None:
            continue
        try:
            fy = int(fy)
        except (TypeError, ValueError):
            continue
        # Prefer 10-K filings over 10-K/A amendments only if both have same date
        existing = obs_by_fy.get(fy)
        if existing is None:
            obs_by_fy[fy] = obs
        else:
            if str(obs.get("filed", "")) > str(existing.get("filed", "")):
                obs_by_fy[fy] = obs
    return {fy: float(o["val"]) for fy, o in obs_by_fy.items() if o.get("val") is not None}


def extract_company_panel(
    facts_payload: Dict[str, Any],
    *,
    ticker: str,
    name: str,
    sector: str,
    industry: str,
    cik: str,
) -> pd.DataFrame:
    """Return a DataFrame indexed by ``fiscal_year`` with all canonical fields.

    For each canonical field we OVERLAY candidate tags in declared priority
    order, year by year. This is more robust than picking a single tag for
    the whole history: if a company changed its XBRL tagging mid-history
    (which is common), we still get continuous coverage.
    """
    concepts_cfg = xbrl_concepts()
    units_pref = concepts_cfg.get("units_preference", ["USD"])
    field_map = concepts_cfg["fields"]
    gaap = facts_payload.get("facts", {}).get("us-gaap", {})

    yearly: Dict[int, Dict[str, float]] = defaultdict(dict)
    coverage: Dict[str, Optional[str]] = {}

    for field_name, field_cfg in field_map.items():
        tags_used: List[str] = []
        per_year: Dict[int, float] = {}
        for tag in field_cfg.get("tags", []):
            block = gaap.get(tag)
            if not block:
                continue
            obs = _select_annual_observations(block, units_pref)
            if not obs:
                continue
            tags_used.append(tag)
            # Fill only the years not already covered by an earlier
            # (higher-priority) tag.
            for fy, val in obs.items():
                per_year.setdefault(fy, val)
        # We store the highest-priority tag in the coverage report; if more
        # than one tag contributed, the entry is suffixed with `+N`.
        if tags_used:
            coverage[field_name] = (
                tags_used[0] if len(tags_used) == 1
                else f"{tags_used[0]}+{len(tags_used) - 1}"
            )
        else:
            coverage[field_name] = None
        for fy, val in per_year.items():
            yearly[fy][field_name] = val

    if not yearly:
        _LOG.warning("[%s] No annual data extracted", ticker)
        return pd.DataFrame()

    rows = []
    for fy in sorted(yearly.keys()):
        row = {
            "ticker": ticker,
            "company_name": name,
            "sector": sector,
            "industry": industry,
            "cik": cik,
            "fiscal_year": fy,
        }
        row.update(yearly[fy])
        rows.append(row)
    df = pd.DataFrame(rows)

    # ----- Total liabilities fallback (row-level) ---------------------- #
    # Detect the row-by-row case where the parser picked
    # LiabilitiesAndStockholdersEquity instead of Liabilities. In US-GAAP
    # LSE = total_assets, so if total_liabilities equals total_assets
    # (within 1 USD rounding) we know the LSE tag was hit and we re-derive.
    if {"total_liabilities", "total_assets", "shareholders_equity"}.issubset(df.columns):
        suspect = (df["total_liabilities"] - df["total_assets"]).abs() < 1.0
        df.loc[suspect, "total_liabilities"] = (
            df.loc[suspect, "total_assets"] - df.loc[suspect, "shareholders_equity"]
        )
        if suspect.any():
            _LOG.info(
                "[%s] Derived total_liabilities = Assets - Equity for %d row(s)",
                ticker, int(suspect.sum()),
            )

    # Row-level fill for missing total_liabilities using assets - equity.
    if "total_liabilities" not in df.columns:
        df["total_liabilities"] = float("nan")
    if {"total_assets", "shareholders_equity"}.issubset(df.columns):
        gap = df["total_liabilities"].isna()
        derive = df["total_assets"] - df["shareholders_equity"]
        df.loc[gap, "total_liabilities"] = derive.loc[gap]

    # ----- Total debt fallback ----------------------------------------- #
    # Build total_debt from long-term + short-term whenever the direct tag
    # didn't yield a value (this covers Ford, GM, DE, etc. who only report
    # the components).
    lt = df.get("long_term_debt", pd.Series(index=df.index, dtype=float))
    st = df.get("short_term_debt", pd.Series(index=df.index, dtype=float))
    if "total_debt" not in df.columns:
        df["total_debt"] = float("nan")
    needs_fill = df["total_debt"].isna()
    composed = lt.fillna(0) + st.fillna(0)
    both_missing = lt.isna() & st.isna()
    composed[both_missing] = float("nan")
    df.loc[needs_fill, "total_debt"] = composed.loc[needs_fill]

    # Capex is often reported as a positive outflow but sometimes as a signed
    # value. Take absolute to make later interpretation easier.
    if "capex" in df.columns:
        df["capex"] = df["capex"].abs()

    df.attrs["coverage"] = coverage
    return df


def build_panel(
    universe_records: Iterable[Any],
    payloads: Dict[str, Optional[Dict[str, Any]]],
) -> pd.DataFrame:
    """Stack per-company panels into one big company-year table."""
    frames: List[pd.DataFrame] = []
    coverage_log: List[Dict[str, Any]] = []
    for rec in universe_records:
        payload = payloads.get(rec.ticker)
        if payload is None:
            _LOG.warning("[%s] No payload, skipping", rec.ticker)
            continue
        df = extract_company_panel(
            payload,
            ticker=rec.ticker,
            name=rec.name,
            sector=rec.sector,
            industry=rec.industry,
            cik=rec.cik_padded,
        )
        if df.empty:
            continue
        frames.append(df)
        cov = df.attrs.get("coverage", {})
        for field, tag in cov.items():
            coverage_log.append(
                {"ticker": rec.ticker, "field": field, "tag_used": tag}
            )
    if not frames:
        _LOG.error("No companies produced any data; panel is empty.")
        return pd.DataFrame()

    panel = pd.concat(frames, ignore_index=True, sort=False)
    panel = panel.sort_values(["ticker", "fiscal_year"]).reset_index(drop=True)
    panel.attrs["coverage_log"] = coverage_log
    return panel
