"""SEC EDGAR Company Facts client.

We use the public ``https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json``
endpoint. The SEC requires every request to send a descriptive ``User-Agent``
header and politely asks consumers to stay under ~10 requests per second.
We default to ~6 req/s and back off exponentially on 429/5xx.

References:
    - https://www.sec.gov/about/developer/edgar-application-programming-interfaces
    - https://www.sec.gov/os/accessing-edgar-data
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests

from .config import companies_config, get_logger, path

_LOG = get_logger(__name__)

_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"


@dataclass
class CompanyRecord:
    ticker: str
    name: str
    cik: str
    sector: str
    industry: str
    priority: str = "medium"

    @property
    def cik_padded(self) -> str:
        return self.cik.zfill(10)


def load_universe() -> List[CompanyRecord]:
    """Parse ``config/companies.yml`` into typed ``CompanyRecord`` objects."""
    cfg = companies_config()
    universe = []
    for item in cfg.get("companies", []):
        if "cik" not in item or item.get("cik") is None:
            _LOG.warning("Skipping %s: missing CIK", item.get("ticker"))
            continue
        universe.append(
            CompanyRecord(
                ticker=item["ticker"],
                name=item["name"],
                cik=str(item["cik"]),
                sector=item.get("sector", "Unknown"),
                industry=item.get("industry", "Unknown"),
                priority=item.get("priority", "medium"),
            )
        )
    _LOG.info("Loaded %d companies from companies.yml", len(universe))
    return universe


class SECClient:
    """Thin polite client around the SEC Company Facts API."""

    def __init__(
        self,
        user_agent: Optional[str] = None,
        request_delay_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
        backoff_seconds: Optional[float] = None,
        cache_dir: Optional[Path] = None,
    ):
        cfg = companies_config().get("ingestion", {})
        env_ua = os.environ.get("CORPORATE_CREDIT_RISK_USER_AGENT")
        self.user_agent = user_agent or env_ua or cfg.get(
            "user_agent",
            "Corporate Credit Risk Monitor (research)",
        )
        self.request_delay = request_delay_seconds or float(cfg.get("request_delay_seconds", 0.15))
        self.max_retries = max_retries if max_retries is not None else int(cfg.get("max_retries", 4))
        self.backoff = backoff_seconds or float(cfg.get("backoff_seconds", 2.0))
        # Default cache directory: data/raw/sec
        from .config import artifact
        default_cache = artifact("sec_raw_dir")
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": self.user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "application/json",
                "Host": "data.sec.gov",
            }
        )

    # ------------------------------------------------------------------ #
    # Single-company download
    # ------------------------------------------------------------------ #
    def fetch_company_facts(
        self, cik: str, *, force: bool = False
    ) -> Optional[Dict[str, Any]]:
        """Download and cache the Company Facts JSON for one CIK."""
        cik_padded = str(cik).zfill(10)
        cache_path = self.cache_dir / f"CIK{cik_padded}.json"
        if cache_path.is_file() and not force:
            try:
                with cache_path.open("r", encoding="utf-8") as fh:
                    return json.load(fh)
            except json.JSONDecodeError:
                _LOG.warning("Cached file %s is corrupt; re-downloading", cache_path)

        url = _COMPANY_FACTS_URL.format(cik=cik_padded)
        data = self._get_with_retry(url)
        if data is None:
            return None
        with cache_path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh)
        return data

    def _get_with_retry(self, url: str) -> Optional[Dict[str, Any]]:
        backoff = self.backoff
        for attempt in range(1, self.max_retries + 1):
            try:
                # Respect rate limit
                time.sleep(self.request_delay)
                resp = self._session.get(url, timeout=30)
            except requests.RequestException as exc:
                _LOG.warning("Attempt %d for %s raised %s", attempt, url, exc)
                if attempt == self.max_retries:
                    return None
                time.sleep(backoff)
                backoff *= 2
                continue
            if resp.status_code == 200:
                try:
                    return resp.json()
                except json.JSONDecodeError as exc:
                    _LOG.error("Bad JSON from %s: %s", url, exc)
                    return None
            if resp.status_code == 404:
                _LOG.error("404 from %s (CIK not found?)", url)
                return None
            if resp.status_code in (429, 500, 502, 503, 504):
                _LOG.warning(
                    "Got %d for %s on attempt %d/%d; sleeping %.1fs",
                    resp.status_code, url, attempt, self.max_retries, backoff,
                )
                time.sleep(backoff)
                backoff *= 2
                continue
            _LOG.error("Unexpected status %d for %s: %s", resp.status_code, url, resp.text[:200])
            return None
        return None

    # ------------------------------------------------------------------ #
    # Batch
    # ------------------------------------------------------------------ #
    def download_universe(
        self,
        records: Iterable[CompanyRecord],
        *,
        force: bool = False,
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        out: Dict[str, Optional[Dict[str, Any]]] = {}
        for rec in records:
            _LOG.info("Fetching %s (CIK=%s, %s)", rec.ticker, rec.cik_padded, rec.sector)
            facts = self.fetch_company_facts(rec.cik_padded, force=force)
            out[rec.ticker] = facts
            if facts is None:
                _LOG.warning("No data for %s (CIK=%s)", rec.ticker, rec.cik_padded)
        ok = sum(1 for v in out.values() if v is not None)
        _LOG.info("Downloaded %d/%d companies successfully", ok, len(out))
        return out
