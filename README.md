# Funnel Intelligence Project

A multi stage e-commerce conversion funnel analyzer with statistical testing,
machine learning predictions, and an interactive dashboard.

**🔗 Live app:** https://funnel-intelligence-dashboard-3zprrdt2jzmbktkzln2swk.streamlit.app/

## What this project does

It models the customer journey across 7 stages:

```
visit → product_view → add_to_cart → checkout_start → payment_info → purchase → repeat_purchase
```

For each stage it computes how many people drop off, slices the data by device,
traffic source, geography, and customer segment, runs statistical tests to tell
whether differences are real or noise, detects daily anomalies, and uses two
machine learning models to predict whether a session will end in a purchase.

## Project structure

```
funnel_project/
├── data/                     # generated CSVs and DuckDB database
├── src/                      # Python source code
│   ├── generate_data.py      # synthetic event data generator
│   ├── load_to_duckdb.py     # loads CSVs into DuckDB
│   ├── funnel_metrics.py     # core funnel math and stats tests
│   ├── train_models.py       # trains logistic regression + XGBoost
│   └── export_for_tableau.py # produces ready to use Tableau CSVs
├── dashboard/
│   └── app.py                # Streamlit dashboard
├── models/                   # saved trained models
├── exports/                  # Tableau ready CSVs and predictions
└── README.md
```

## How to run it

### 1. Install dependencies

```
pip install duckdb pandas numpy scipy scikit learn xgboost shap streamlit plotly joblib
```

(If your shell complains about hyphens in scikit-learn, that is the actual
package name. The project itself does not use hyphens in any output.)

### 2. Generate the data

```
python src/generate_data.py
```

This creates 6 months of synthetic events for 50,000 users (about 470,000 events
total) with realistic patterns built in. Takes about 2 minutes.

### 3. Load into DuckDB

```
python src/load_to_duckdb.py
```

Creates `data/funnel.duckdb` with three tables: users, products, events.

### 4. Train the models

```
python src/train_models.py
```

Trains a logistic regression model and an XGBoost model to predict purchase
probability. Saves to `models/`. Prints AUC scores.

### 5. Export for Tableau (optional)

```
python src/export_for_tableau.py
```

Writes pre-aggregated CSVs to `exports/` that can be opened directly in
Tableau without any further work.

### 6. Launch the dashboard

```
streamlit run dashboard/app.py
```

Opens at http://localhost:8501 with five pages.

## What the dashboard shows

**Funnel Overview** — top level funnel chart with filters, key metrics, and
median time between stages.

**Segment Deep Dive** — split the funnel by device, traffic source, geography,
or customer segment. Includes a two-proportion z-test to check whether
differences between any two segments are statistically significant.

**Cohort Analysis** — heatmap showing how each signup-month cohort progresses
through the funnel.

**Anomaly Feed** — daily conversion time series for any stage transition. Days
that deviate more than 2 standard deviations from the 14-day rolling mean are
flagged automatically.

**Live Session Scoring** — input the details of a hypothetical session and get
a purchase probability from both models, plus an explanation of which factors
are pushing the prediction up or down.

## Patterns built into the data

The synthetic generator deliberately includes patterns so the analytics layer
finds real signal. The big ones:

- Mobile users have a harder time at the payment stage than desktop users
- Paid social traffic converts worse than organic, especially on expensive items
- A simulated payment processor outage in the third week of December causes a
  conversion dip on mobile
- Loyal customers convert about 25% better than new customers at every stage
- Email traffic warms up users so they reach product views and carts faster

These patterns show up in the dashboard and in the SHAP feature importance
ranking from the XGBoost model.

## What was intentionally kept simple

- The data is synthetic, not real customer data
- The dashboard runs locally, not deployed
- The AI diagnostic layer (LLM that auto-writes drop-off explanations) is
  scoped for the next phase, not this build

## Tech stack

Python, Pandas, DuckDB, scikit learn, XGBoost, SHAP, scipy, Streamlit, Plotly.
