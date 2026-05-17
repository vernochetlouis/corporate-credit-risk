"""Fetch SEC EDGAR Company Facts JSON for every company in companies.yml.

Usage:
    python scripts/download_sec_data.py [--force]

The raw JSON payloads are cached in ``data/raw/sec/CIK##########.json``.
Re-running the script without ``--force`` will reuse the local cache.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python scripts/foo.py` from project root without an install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from corporate_risk.config import get_logger
from corporate_risk.sec_client import SECClient, load_universe

_LOG = get_logger("scripts.download_sec_data")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download SEC EDGAR Company Facts.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached.")
    parser.add_argument("--ticker", action="append", default=[], help="Restrict to one or more tickers.")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Exit 0 even if some companies failed to download.",
    )
    args = parser.parse_args()

    universe = load_universe()
    if args.ticker:
        wanted = {t.upper() for t in args.ticker}
        universe = [c for c in universe if c.ticker.upper() in wanted]
        if not universe:
            _LOG.error("No companies matched the requested tickers: %s", args.ticker)
            return 2

    client = SECClient()
    results = client.download_universe(universe, force=args.force)
    missing = [t for t, v in results.items() if v is None]
    if missing:
        _LOG.warning("%d companies missing: %s", len(missing), ", ".join(missing))
    _LOG.info("Cached files in %s", client.cache_dir)
    if missing and not args.allow_partial:
        _LOG.error(
            "Failing with exit code 1 because %d companies could not be downloaded. "
            "Re-run with --allow-partial to ignore.", len(missing),
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
