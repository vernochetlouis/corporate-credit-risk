# Project 03 — Corporate Credit Risk · Run instructions

## 1. Prerequisites

- Python 3.11
- Unified portfolio env `ds_finance_portfolio_env`.
- Internet access (SEC EDGAR, Yahoo Finance, FRED).
- Optional: a FRED API key for macro data.

## 2. Configure

- The issuer universe and key parameters are in `config/`.
- For FRED, set the environment variable `FRED_API_KEY` (do **not**
  hard-code it). A free key is available at
  https://fred.stlouisfed.org/ .

```bash
# Windows PowerShell
$env:FRED_API_KEY = "your_key_here"
# bash / zsh
export FRED_API_KEY=your_key_here
```

## 3. Run the master notebook

```bash
cd projects/03_corporate_credit_risk
jupyter lab notebook.ipynb
```

The notebook prefers pre-computed parquet artefacts under
`data/processed/` if present; otherwise it explains which pipeline
step to run.

## 4. Regenerate the pipeline

```bash
# from projects/03_corporate_credit_risk/
python -m corporate_risk.sec_client              # SEC ingestion (slow — rate-limited)
python -m corporate_risk.feature_engineering     # ratios + peer groups
python -m corporate_risk.anomaly                 # anomaly flags
python -m corporate_risk.scoring                 # composite risk score
python -m corporate_risk.stress_testing          # macro scenarios
```

## 5. Folder map

| Path | Content |
|---|---|
| `data/raw/sec/` | SEC EDGAR cache (not versioned, can be large) |
| `data/processed/` | parquet artefacts (not versioned) |
| `data/external/` | optional external feeds |
| `corporate_risk/` | importable pipeline |
| `notebooks/` | step-by-step notebooks |
| `config/` | universe + pipeline configuration |
| `reports/` | limitations note, figures |
| `outputs/` | additional exports (not versioned by default) |
| `app/` | optional Streamlit dashboard |
| `logs/` | local logs (not versioned) |

## 6. Troubleshooting

- **SEC throttling (429)** — be patient, the client respects the rate
  limit. Re-running picks up from cache.
- **FRED 401** — check `FRED_API_KEY`.
- **Stale parquet** — delete the affected file under `data/processed/`
  and re-run the corresponding `corporate_risk` module.

## 7. What NOT to do

- Do **not** use `QPE_QC_env`.
- Do **not** commit `data/raw/sec/`, `data/processed/`, `logs/` or any
  API key.
- Do **not** put a real API key in `config/` or in any committed file.
