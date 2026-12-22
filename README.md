```text
# Checkout Conversion, Margin & Fraud Triage Engine

> **Problem:** Checkout conversion dropped on specific payment rails and mobile app versions while blanket discounts and chargebacks compressed net contribution margin.  
> **Method:** DuckDB star-schema SQL audits, session-level SRM/peeking A/B diagnostics, leakage-free point-in-time feature engineering, and `TimeSeriesSplit` evaluation comparing `LogisticRegression` against calibrated gradient boosting (`HistGradientBoostingClassifier` fallback on Windows due to a native `LightGBM` DLL `OSError`).  
> **Simulated ₹ Impact:** Isolates the Week 11 `UPI` + `v4.12.0` latency spike (`p99 = 5,401.7 ms`, `-5.63 pp` vs. 4-week baseline), blocks an Android SRM-broken A/B rollout (`chi2 = 40.30`, `p = 2.18e-10`), surfaces Week 8 promo margin compression, and yields `₹3,003.48` OOF savings at threshold `0.0833` (`recall = 0.05%`, `TP = 1`, `FP = 1`, `FN = 2090` on 88,215 OOF orders).

> **Synthetic Data Disclosure:** All telemetry in this repository (~85,000 users, ~250,000 checkout attempts across 6 months from `2026-06-01`) is **synthetically generated** by `src/generate_data.py` (`seed=42`) with intentional anomalies for portfolio and decision-science validation. Nothing here represents real company metrics or live production data.

---

## Architecture

```text
data/raw/*.parquet & *.csv (seed=42 synthetic star schema)
        │
        ├──▶ DuckDB SQL (sql/01..04) ──▶ Funnel RCA, Cohort Retention, Margin, SRM Gate
        │
        ├──▶ src/features.py ──▶ Leakage-free point-in-time features (closed="left", merge_asof)
        │        │
        │        ├──▶ src/ab_diagnostics.py ──▶ SRM χ², MDE/power, peeking FPR, CI plot
        │        └──▶ src/train_evaluate.py ──▶ TimeSeriesSplit LogReg vs. Calibrated GBDT (LGBM + HGB fallback)
        │                     │
        │                     ▼
        │             src/cost_threshold.py ──▶ Expected ₹ loss curve & 3-tier policy
        │                     │
        │                     ▼
        └──▶ app/dashboard.py + reports/executive_brief.md + reports/figures/*.png

```

---

## Repository Structure

```text
checkout-margin-fraud-engine/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                         # Generated synthetic CSVs/Parquet
│   └── processed/                   # DuckDB warehouse, fraud_features.parquet, fraud_oof_predictions.parquet
├── sql/
│   ├── 01_schema_and_load.sql       # Star-schema DDL, Parquet load, referential/discount audit
│   ├── 02_funnel_and_rca.sql        # Stepwise funnel, latency buckets, Week 11 UPI RCA
│   ├── 03_cohort_and_margin.sql     # Cohort retention & net contribution margin after promos/refunds/chargebacks
│   └── 04_ab_srm_diagnostics.sql    # Session-level SRM gate, OS guardrails, early-window balance
├── src/
│   ├── generate_data.py             # Reproducible synthetic data generator (seed=42)
│   ├── features.py                  # Vectorized Pandas + leakage-free point-in-time features
│   ├── ab_diagnostics.py            # SRM chi-square, MDE/power, peeking simulation, CI plots
│   ├── train_evaluate.py            # TimeSeriesSplit CV, LogReg baseline, LightGBM + HGB fallback, Platt calibration
│   └── cost_threshold.py            # Expected-cost optimizer (₹ loss curve across thresholds)
├── app/
│   └── dashboard.py                 # Streamlit app (3 tabs: RCA, A/B Audit, Fraud Cost Simulator)
├── reports/
│   ├── executive_brief.md           # 1-page decision memo (HOLD / PATCH / GUARDRAIL / DEPLOY)
│   ├── ab_diagnostics.json
│   ├── model_metrics.json
│   ├── cost_policy.json
│   └── figures/                     # Saved PNGs (AB diagnostics, PR/calibration curves, cost curve)
└── tests/
    └── test_features.py             # Leakage, backward-asof join, and NaN/margin sanity checks

```

---

## Quickstart & Environment Notes

### 1. Environment Setup

* **Windows (`cmd.exe`):**
```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --timeout 180 --retries 8 -r requirements.txt
python -m pip install --force-reinstall --no-cache-dir --timeout 180 --retries 8 "pyarrow>=17.0.0,<19.0.0"

```


* **WSL Ubuntu / Bash:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --timeout 180 --retries 8 -r requirements.txt

```



### 2. End-to-End Execution

```cmd
python src/generate_data.py --seed 42 --users 85000 --checkouts 250000 --start-date 2026-06-01
mkdir data\processed 2>nul
python -c "import pathlib, duckdb; con = duckdb.connect('data/processed/checkout_engine.duckdb'); [print(f'=== {p} ===\n', con.execute(pathlib.Path(p).read_text(encoding='utf-8')).fetchdf().to_string(index=False)) for p in ['sql/01_schema_and_load.sql','sql/02_funnel_and_rca.sql','sql/03_cohort_and_margin.sql','sql/04_ab_srm_diagnostics.sql']]"
python src/features.py
python src/ab_diagnostics.py
python src/train_evaluate.py --splits 5 --seed 42
python src/cost_threshold.py --chargeback-fee 250 --review-cost 35 --haircut 0.25
pytest -q
streamlit run app/dashboard.py

```


```