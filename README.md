# 03 — Corporate Credit Risk Monitor

Monitor corporate financial distress from SEC filings, peer benchmarks,
anomaly detection and macro stress scenarios.

## 1. Business context

Credit-risk teams that lend to or invest in corporates need a continuous
view of issuer health. Public filings (10-K, 10-Q via SEC EDGAR), market
data and macro variables provide the raw material. Aggregating them
into comparable financial ratios, peer-group benchmarks, anomaly flags
on unusual changes, a composite risk score with block-level
attribution, and macro stress scenarios (e.g. rates +200 bps, GDP −2 %)
gives a credit officer a defendable early-warning system. This project
implements the full pipeline.

## 2. Objective

Produce a per-company composite risk score and stress-tested view,
backed by reproducible SEC ingestion, financial-ratio engineering and
anomaly detection.

## 3. Dataset

| Attribute | Value |
|---|---|
| Source | SEC EDGAR (companyfacts / submissions), Yahoo Finance, FRED |
| Universe | 50 S&P 500 non-financial issuers, hand-curated across 8 sectors (configurable in `config/companies.yml`); banks and insurers excluded because their ratios are not directly comparable |
| Granularity | Annual financials over 10 fiscal years (~493 firm-year rows) + monthly macro |
| Volume | ~ 200 MB raw filings cache |

The SEC cache is **not** versioned. See [`instructions.md`](instructions.md).

## 4. Methodology

1. **Universe selection** — choose the issuers to cover.
2. **SEC ingestion** — pull XBRL company-facts, normalise into a
   panel of financial statements.
3. **Financial ratios** — leverage, liquidity, profitability, coverage.
4. **Peer-group analysis** — sector / size buckets.
5. **Anomaly detection** — isolation-forest / robust z-scores on ratio
   deltas.
6. **Risk scoring & explainability** — composite score (0–100) with
   block-weighted decomposition into solvency / liquidity /
   profitability / deterioration / anomaly contributions.
7. **Macro stress testing** — what-if shocks on key drivers.
8. **Dashboard demo** — final outputs.

## 5. Notebook structure

Single entry-point: [`notebook.ipynb`](notebook.ipynb).

Detailed step-by-step under `notebooks/`:

| Notebook | Topic |
|---|---|
| `01_universe_selection.ipynb` | Issuer universe |
| `02_sec_data_ingestion.ipynb` | SEC EDGAR ingestion |
| `03_financial_ratio_engineering.ipynb` | Ratio engineering |
| `04_peer_group_analysis.ipynb` | Sector / size benchmarks |
| `05_anomaly_detection.ipynb` | Anomaly detection on ratio dynamics |
| `06_risk_scoring_and_explainability.ipynb` | Composite score + block-weighted decomposition |
| `07_macro_stress_testing.ipynb` | Stress scenarios |
| `08_dashboard_demo.ipynb` | Dashboard / final outputs |

## 6. Main techniques

- SEC XBRL parsing — robust extraction from company facts
- Financial ratio engineering — leverage, liquidity, profitability, coverage
- Isolation Forest / robust z-scores — anomaly detection
- Composite scoring — weighted normalised ratios (5 blocks, piecewise-linear thresholds)
- Block-weighted attribution — each company's score decomposed into solvency / liquidity / profitability / deterioration / anomaly
- Macro stress scenarios — sensitivity to rates / GDP shocks

## 7. Key outputs

- `data/processed/company_financial_panel.parquet` — clean panel
- `data/processed/company_ratios.parquet` — engineered ratios
- `data/processed/company_anomaly.parquet` — anomaly flags
- `data/processed/company_risk_scores.parquet` — final scores
- `data/processed/company_stress_results.parquet` — stress outputs
- `data/processed/macro_series.parquet` — macro inputs
- `data/processed/coverage_report.csv` — universe coverage diagnostic
- `reports/figures/` — anomaly heatmaps, stress curves, risk scatter plots
- `reports/limitations.md` — scope and caveats

## 8. How to run

See [`instructions.md`](instructions.md). Quick path:

```bash
cd projects/03_corporate_credit_risk
jupyter lab notebook.ipynb
```

Regenerate the pipeline (heavy — pulls SEC data):

```bash
python -m corporate_risk.sec_client          # ingest SEC company facts
python -m corporate_risk.feature_engineering # ratios + peer groups
python -m corporate_risk.anomaly             # anomaly flags
python -m corporate_risk.scoring             # composite risk score
python -m corporate_risk.stress_testing      # macro scenarios
```

A FRED API key is optional but recommended (see
`config/` and `instructions.md`).

## 9. Results summary

On the latest fiscal year (FY 2025) across the 50-company universe:

| Risk band | n | Examples |
|---|---:|---|
| Low (score < 25) | 6 | META, NVDA, GOOGL, NKE, TSLA |
| Moderate (25–50) | 33 | AAPL, MSFT, AMZN, JNJ, CAT, … |
| Elevated (≥ 50) | 11 | DOW, PFE, ABBV, INTC, VZ |

Composite score distribution (FY 2025): median **40.7**, IQR 31.7–47.7,
range 9.8–60.7 on the 0–100 scale.

Anomaly detection flagged **50 firm-years out of 493** (~10 %) using
Isolation Forest + univariate robust z-scores on ratio dynamics.

Macro stress (50 issuers × 6 scenarios = 300 stressed firm-years):

| Scenario | Band changes vs base |
|---|---:|
| Revenue shock ×0.80 (–20 %) | 30 / 50 |
| Revenue shock ×0.90 (–10 %) | 20 / 50 |
| Interest expense ×1.25 | 0 / 50 |
| Interest expense ×1.50 | 0 / 50 |
| Operating cash-flow ×0.80 | 0 / 50 |
| Operating cash-flow ×0.60 | 3 / 50 |

Revenue shocks are the dominant driver — under a –20 % revenue
scenario, 60 % of the universe steps up at least one risk band, which
matches the credit-officer intuition that top-line resilience is the
single most useful early-warning signal in this kind of monitoring.

Per-company score decomposition (solvency / liquidity / profitability
/ deterioration / anomaly) is available in
`data/processed/company_risk_scores.parquet` and surfaced in
`notebook.ipynb`.

## 10. Limitations

- SEC ingestion depends on the EDGAR rate limits — full re-runs are
  slow.
- Macro stress scenarios are stylised; not a regulatory stress test.
- Composite scoring weights are heuristic, not calibrated against
  default events.
- Universe is intentionally narrow for portfolio purposes.

## 11. Summary

Reproducible corporate credit-risk monitor on 50 S&P 500
non-financial issuers (10 fiscal years, 493 firm-years). SEC EDGAR
XBRL ingestion, ratio engineering, peer-relative z-scores,
Isolation-Forest anomaly detection (~10 % flagged), and a 0–100
composite score with block-weighted attribution. Macro stress (revenue
/ rates / OCF shocks) re-scores the universe and surfaces 50+ band
changes under –20 % revenue, isolating the issuers most sensitive to a
top-line slowdown.
