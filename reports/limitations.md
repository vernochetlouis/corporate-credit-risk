# Limitations

## 1. Score is a heuristic, not a supervised model

The Corporate Credit Risk Score is built from analyst-defined
ratio thresholds and weights. It is **not** trained against an
observed default / downgrade target. Consequences:

- The score is **internally consistent and explainable**, but it is
  **not calibrated** in probability-of-default terms.
- A company with score = 80 is *not* "twice as risky" as a company with
  score = 40. The score is **ordinal**, useful for ranking and triage.

## 2. SEC XBRL data quality

- Concept coverage is uneven across companies. Some report
  `LiabilitiesAndStockholdersEquity` rather than `Liabilities`; the
  parser derives the missing field but the derivation might disagree
  with the company's own debt-policy presentation.
- Annual ("FP=FY") filings are used. Quarterly trends are not
  captured.
- Some restatements appear several years later. We keep the
  **latest filing** for a given fiscal year (the most recent restated
  view).
- 10-K filings for companies with non-December fiscal year ends
  (e.g. Apple, Nike) are aligned on fiscal year, not calendar year,
  which can create apparent year-on-year jumps when comparing across
  companies.

## 3. Universe scope

- Only **50 US-listed corporates** in the MVP.
- **Financials excluded**: bank balance-sheet ratios (Tier-1, leverage
  ratio, NPL ratio) are not represented in this scoring engine.
- Universe is **survivorship-biased**: delisted, bankrupt or acquired
  issuers are not in `companies.yml`.

## 4. Stress testing

- Shocks are **multiplicative** on a single field at a time.
- Propagation is **linear** (a revenue Δ flows 1:1 to net income,
  implicitly assuming a 100 % variable-cost structure). This
  overstates the P&L sensitivity for fixed-cost businesses.
- No correlation across counterparties is modelled (no portfolio-level
  stress).
- The default scenarios are **deterministic**; no Monte Carlo.

## 5. Anomaly detection

- Isolation Forest with `contamination = 0.10` is a heuristic. The
  exact share of flagged anomalies depends on the contamination
  hyperparameter.
- KMeans `k = 5` clusters can be unstable on small panels; we set
  `n_init = 10` and a fixed random state for reproducibility, but the
  cluster ids themselves carry no business meaning.

## 6. Macro signals

- FRED is fetched best-effort: if the public CSV endpoint is
  unavailable (network, throttling), the macro file is empty and
  macro context is simply hidden in the dashboard. The scoring engine
  does **not** depend on FRED in the MVP — macro features are
  candidates for a future extension.

## 7. NLP / 10-K text

- The text of 10-K filings (Risk Factors section, MD&A, etc.) is not
  used. NLP-on-10-K is listed as a future-work extension in the
  methodology report.

## 8. Local-only by design

The platform is local-only by design. There is no API endpoint, no
cloud deployment, no scheduler. Re-running it on a schedule is left
to the user (e.g. via Windows Task Scheduler or `cron`).
