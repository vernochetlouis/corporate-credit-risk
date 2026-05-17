"""Unit tests for the SEC client and the XBRL parser (no network)."""

from __future__ import annotations

from corporate_risk.sec_client import load_universe
from corporate_risk.xbrl_parser import extract_company_panel


def test_load_universe_returns_records():
    universe = load_universe()
    assert len(universe) >= 30, "We should have at least 30 companies in the YAML"
    # No financial institutions in the MVP universe.
    sectors = {c.sector for c in universe}
    assert "Financials" not in sectors


def test_load_universe_ciks_are_strings_of_digits():
    universe = load_universe()
    for rec in universe:
        assert rec.cik_padded.isdigit()
        assert len(rec.cik_padded) == 10


def test_extract_company_panel_handles_typical_payload():
    payload = {
        "cik": "320193",
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"end": "2021-09-25", "val": 1000, "fy": 2021, "fp": "FY", "filed": "2021-10-01"},
                            {"end": "2022-09-24", "val": 1100, "fy": 2022, "fp": "FY", "filed": "2022-10-01"},
                            {"end": "2022-06-30", "val": 250,  "fy": 2022, "fp": "Q3", "filed": "2022-07-01"},
                        ]
                    }
                },
                "Assets": {
                    "units": {"USD": [
                        {"end": "2021-09-25", "val": 2000, "fy": 2021, "fp": "FY", "filed": "2021-10-01"},
                        {"end": "2022-09-24", "val": 2200, "fy": 2022, "fp": "FY", "filed": "2022-10-01"},
                    ]}
                },
                "NetIncomeLoss": {
                    "units": {"USD": [
                        {"end": "2022-09-24", "val": 120, "fy": 2022, "fp": "FY", "filed": "2022-10-01"},
                    ]}
                },
            }
        }
    }
    df = extract_company_panel(
        payload, ticker="AAPL", name="Apple Inc.", sector="Technology",
        industry="Hardware", cik="0000320193",
    )
    assert not df.empty
    # Quarterly observation must NOT be picked up.
    assert (df["fiscal_year"] == 2022).any()
    row_22 = df[df["fiscal_year"] == 2022].iloc[0]
    assert row_22["revenue"] == 1100  # FY entry, not the Q3 250
    assert row_22["total_assets"] == 2200
    assert row_22["net_income"] == 120
    # 2021 has no net_income -> NaN, but should still produce a row.
    row_21 = df[df["fiscal_year"] == 2021].iloc[0]
    assert row_21["revenue"] == 1000
    assert "net_income" not in row_21 or row_21.get("net_income") != row_21.get("net_income")  # NaN


def _liabilities_from_lse_payload():
    """Synthetic payload where the issuer only reports
    LiabilitiesAndStockholdersEquity, not Liabilities."""
    return {
        "facts": {
            "us-gaap": {
                "Assets": {"units": {"USD": [
                    {"end": "2022-12-31", "val": 1000, "fy": 2022, "fp": "FY", "filed": "2023-01-01"},
                ]}},
                "LiabilitiesAndStockholdersEquity": {"units": {"USD": [
                    {"end": "2022-12-31", "val": 1000, "fy": 2022, "fp": "FY", "filed": "2023-01-01"},
                ]}},
                "StockholdersEquity": {"units": {"USD": [
                    {"end": "2022-12-31", "val": 400, "fy": 2022, "fp": "FY", "filed": "2023-01-01"},
                ]}},
            }
        }
    }


def test_lse_fallback_derives_total_liabilities():
    df = extract_company_panel(
        _liabilities_from_lse_payload(),
        ticker="MRK", name="Merck & Co.", sector="Healthcare",
        industry="Pharma", cik="0000310158",
    )
    row = df[df["fiscal_year"] == 2022].iloc[0]
    # Expect 1000 - 400 = 600, NOT the raw 1000 from LSE.
    assert row["total_liabilities"] == 600


def test_total_debt_composition_from_lt_and_st():
    payload = {
        "facts": {
            "us-gaap": {
                "Assets": {"units": {"USD": [{"end": "2022-12-31", "val": 1000, "fy": 2022, "fp": "FY", "filed": "2023-01-01"}]}},
                "LongTermDebtNoncurrent": {"units": {"USD": [{"end": "2022-12-31", "val": 200, "fy": 2022, "fp": "FY", "filed": "2023-01-01"}]}},
                "LongTermDebtCurrent": {"units": {"USD": [{"end": "2022-12-31", "val": 50, "fy": 2022, "fp": "FY", "filed": "2023-01-01"}]}},
            }
        }
    }
    df = extract_company_panel(
        payload, ticker="F", name="Ford", sector="Consumer Discretionary",
        industry="Auto", cik="0000037996",
    )
    row = df[df["fiscal_year"] == 2022].iloc[0]
    assert row["total_debt"] == 250


def test_cross_tag_year_overlay():
    """A company that used Revenues until 2019 then switched to
    RevenueFromContractWithCustomerExcludingAssessedTax in 2020 should
    have continuous revenue coverage."""
    payload = {
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": [
                    {"end": "2019-12-31", "val": 900, "fy": 2019, "fp": "FY", "filed": "2020-01-01"},
                ]}},
                "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
                    {"end": "2020-12-31", "val": 950, "fy": 2020, "fp": "FY", "filed": "2021-01-01"},
                    {"end": "2021-12-31", "val": 1000, "fy": 2021, "fp": "FY", "filed": "2022-01-01"},
                ]}},
            }
        }
    }
    df = extract_company_panel(
        payload, ticker="X", name="X", sector="Tech", industry="SaaS", cik="0000000001",
    )
    by_year = dict(zip(df["fiscal_year"], df["revenue"]))
    assert by_year[2019] == 900   # filled by primary tag
    assert by_year[2020] == 950   # filled by fallback tag
    assert by_year[2021] == 1000  # filled by fallback tag
