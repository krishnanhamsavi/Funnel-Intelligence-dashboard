# Funnel Intelligence

> A multi-stage e-commerce conversion funnel analyzer — statistical testing, machine-learning prediction, and an interactive dashboard, end to end.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://funnel-intelligence-dashboard-3zprrdt2jzmbktkzln2swk.streamlit.app/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Built with](https://img.shields.io/badge/built%20with-Streamlit%20%C2%B7%20DuckDB%20%C2%B7%20XGBoost-black)

**Live app →** https://funnel-intelligence-dashboard-3zprrdt2jzmbktkzln2swk.streamlit.app/

---

## Overview

Most funnel reporting stops at a single number: *"we convert at 2%."* That tells you nothing about **where** users drop off, **which** segments leak worst, or whether a daily dip is a real problem or just noise.

Funnel Intelligence traces every session across a seven-stage e-commerce journey and answers the questions a growth team actually asks:

- **Where** do users drop off, stage by stage?
- **Which** segments — device, traffic source, geography, customer type — leak the most?
- Is a difference between segments **statistically real**, or just random variation?
- Which days are **anomalies** worth investigating?
- For a given session, **how likely is a purchase**, and which factors drive that prediction?

It runs on a synthetic dataset of **~470,000 events across 50,000 users over 6 months**, with realistic behavioral patterns built in so the analytics layer has genuine signal to find.

## The funnel

```
visit → product_view → add_to_cart → checkout_start → payment_info → purchase → repeat_purchase
```

For each transition, the app computes drop-off, slices it by segment, tests it for significance, and flags anomalies.

## Dashboard

The Streamlit app has five pages:

| Page | What it does |
|------|--------------|
| **Funnel Overview** | Top-level funnel chart with filters, key metrics, and median time between stages. |
| **Segment Deep Dive** | Split the funnel by device, traffic source, geography, or customer segment — with a two-proportion z-test to check whether the gap between any two segments is statistically significant. |
| **Cohort Analysis** | Heatmap of how each signup-month cohort progresses through the funnel. |
| **Anomaly Feed** | Daily conversion time series for any stage transition; days deviating more than 2 standard deviations from the 14-day rolling mean are flagged automatically. |
| **Live Session Scoring** | Enter a hypothetical session and get a purchase probability from both models, plus a SHAP explanation of which factors push the prediction up or down. |

## Tech stack

**Data & storage:** Python · Pandas · NumPy · DuckDB
**Statistics & ML:** SciPy · scikit-learn · XGBoost · SHAP
**App & viz:** Streamlit · Plotly

## How it works

1. **Synthetic data generation** — realistic events for 50,000 users over 6 months (~470k events).
2. **DuckDB warehouse** — fast, in-process SQL over the full event log (users, products, events).
3. **Funnel & statistics** — stage-by-stage drop-off, segmentation, and two-proportion z-tests.
4. **Anomaly detection** — rolling 14-day mean with a 2σ threshold per stage transition.
5. **Prediction** — logistic regression and XGBoost models score per-session purchase probability, explained with SHAP.

## Project structure

```
funnel_project/
├── data/                     # generated CSVs and DuckDB database
├── src/                      # Python source code
│   ├── generate_data.py      # synthetic event data generator
│   ├── load_to_duckdb.py     # loads CSVs into DuckDB
│   ├── funnel_metrics.py     # core funnel math and stats tests
│   ├── train_models.py       # trains logistic regression + XGBoost
│   └── export_for_tableau.py # produces ready-to-use Tableau CSVs
├── dashboard/
│   └── app.py                # Streamlit dashboard
├── models/                   # saved trained models
├── exports/                  # Tableau-ready CSVs and predictions
└── README.md
```

## Run it locally

### 1. Install dependencies

```bash
pip install duckdb pandas numpy scipy scikit-learn xgboost shap streamlit plotly joblib
```

### 2. Generate the data

```bash
python src/generate_data.py
```

Creates 6 months of synthetic events for 50,000 users (~470,000 events) with realistic patterns built in. Takes about 2 minutes.

### 3. Load into DuckDB

```bash
python src/load_to_duckdb.py
```

Builds `data/funnel.duckdb` with three tables: `users`, `products`, `events`.

### 4. Train the models

```bash
python src/train_models.py
```

Trains the logistic regression and XGBoost models, saves them to `models/`, and prints AUC scores.

### 5. Export for Tableau (optional)

```bash
python src/export_for_tableau.py
```

Writes pre-aggregated, Tableau-ready CSVs to `exports/`.

### 6. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

Opens at `http://localhost:8501` with all five pages.

## Patterns built into the data

The generator deliberately seeds patterns so the analytics layer surfaces real signal:

- Mobile users struggle at the **payment** stage more than desktop users.
- Paid social traffic converts worse than organic, especially on expensive items.
- A simulated payment-processor outage in the third week of December causes a conversion dip on mobile.
- Loyal customers convert ~25% better than new customers at every stage.
- Email traffic warms users up, so they reach product views and carts faster.

These all surface in the dashboard and in the XGBoost SHAP feature-importance ranking.

## Scope & notes

- The dataset is **synthetic**, not real customer data.
- An **LLM diagnostic layer** that auto-writes drop-off explanations is scoped for a future phase, not this build.

## License

MIT
