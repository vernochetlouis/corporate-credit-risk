"""Build the financial panel from cached SEC data.

Reads JSON payloads from ``data/raw/sec/`` (download them first with
``scripts/download_sec_data.py``) and writes:

* ``data/processed/company_financial_panel.parquet`` - the canonical panel
* ``data/processed/coverage_report.csv`` - which XBRL tag was used per field
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from corporate_risk.config import artifact, companies_config, get_logger
from corporate_risk.sec_client import load_universe
from corporate_risk.xbrl_parser import build_panel

_LOG = get_logger("scripts.build_panel_dataset")


def _load_cached_payloads(universe) -> dict:
    cache_dir = artifact("sec_raw_dir")
    payloads: dict = {}
    for rec in universe:
        p = cache_dir / f"CIK{rec.cik_padded}.json"
        if not p.is_file():
            _LOG.warning("[%s] cache miss at %s", rec.ticker, p)
            payloads[rec.ticker] = None
            continue
        try:
            with p.open("r", encoding="utf-8") as fh:
                payloads[rec.ticker] = json.load(fh)
        except json.JSONDecodeError as exc:
            _LOG.error("[%s] corrupt cache: %s", rec.ticker, exc)
            payloads[rec.ticker] = None
    return payloads


def main() -> int:
    universe = load_universe()
    payloads = _load_cached_payloads(universe)

    panel = build_panel(universe, payloads)
    if panel.empty:
        _LOG.error("Panel is empty - did you run download_sec_data.py first?")
        return 1

    # Apply the rolling history window declared in companies.yml.
    history_years = int(companies_config().get("ingestion", {}).get("history_years", 0))
    if history_years and history_years > 0:
        latest = int(panel["fiscal_year"].max())
        cutoff = latest - history_years
        before = len(panel)
        panel = panel[panel["fiscal_year"] >= cutoff].reset_index(drop=True)
        _LOG.info(
            "Applied history_years=%d window: kept FY >= %d (%d -> %d rows)",
            history_years, cutoff, before, len(panel),
        )

    out_path = artifact("panel_parquet")
    panel.to_parquet(out_path, index=False)
    _LOG.info("Wrote panel: %s (%d rows, %d companies)",
              out_path, len(panel), panel["ticker"].nunique())

    coverage = pd.DataFrame(panel.attrs.get("coverage_log", []))
    if not coverage.empty:
        cov_path = out_path.with_name("coverage_report.csv")
        coverage.to_csv(cov_path, index=False)
        _LOG.info("Wrote coverage report: %s", cov_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
