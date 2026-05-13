"""
ML prediction layer.

For each user session that reached at least the product_view stage, we
construct features describing the early behavior, then train two models to
predict whether the session will end in a purchase:

  1. Logistic regression  - interpretable baseline (ties to fraud detection
                            background where interpretability matters)
  2. XGBoost              - higher accuracy, with SHAP for explanations

Outputs:
  - models saved to models/
  - feature importance and SHAP summary saved to exports/
  - test set metrics printed
"""

from pathlib import Path
import duckdb
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, classification_report, precision_recall_curve, average_precision_score
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import xgboost as xgb
import shap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "funnel.duckdb"
MODELS_DIR = PROJECT_ROOT / "models"
EXPORTS_DIR = PROJECT_ROOT / "exports"
MODELS_DIR.mkdir(exist_ok=True)
EXPORTS_DIR.mkdir(exist_ok=True)


def build_session_features() -> pd.DataFrame:
    """
    Build one row per session with features observable by the time the user
    reaches the product_view stage. Target = did the session end in purchase.
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)

    query = """
        WITH session_summary AS (
            SELECT
                e.session_id,
                e.user_id,
                MIN(e.timestamp) AS session_start,
                MAX(CASE WHEN e.event_type='product_view' THEN 1 ELSE 0 END) AS reached_view,
                MAX(CASE WHEN e.event_type='add_to_cart' THEN 1 ELSE 0 END) AS reached_cart,
                MAX(CASE WHEN e.event_type='checkout_start' THEN 1 ELSE 0 END) AS reached_checkout,
                MAX(CASE WHEN e.event_type='payment_info' THEN 1 ELSE 0 END) AS reached_payment,
                MAX(CASE WHEN e.event_type='purchase' THEN 1 ELSE 0 END) AS purchased,
                ANY_VALUE(e.device) AS device,
                ANY_VALUE(e.traffic_source) AS traffic_source,
                ANY_VALUE(e.geography) AS geography,
                ANY_VALUE(e.product_id) AS product_id
            FROM events e
            WHERE e.event_type IN ('visit','product_view','add_to_cart',
                                   'checkout_start','payment_info','purchase')
            GROUP BY e.session_id, e.user_id
        )
        SELECT s.*,
               u.segment, u.lifetime_value,
               p.category, p.price, p.margin_pct,
               EXTRACT(hour FROM s.session_start)::INTEGER AS hour_of_day,
               EXTRACT(dow FROM s.session_start)::INTEGER AS day_of_week
        FROM session_summary s
        JOIN users u ON s.user_id = u.user_id
        LEFT JOIN products p ON s.product_id = p.product_id
        WHERE s.reached_view = 1
    """

    df = con.execute(query).df()
    con.close()

    # Drop sessions that didn't actually touch a product
    df = df.dropna(subset=["product_id"])
    print(f"  built features for {len(df):,} sessions")
    print(f"  positive (purchase) rate: {df['purchased'].mean():.3f}")
    return df


def train_models(df: pd.DataFrame):
    feature_cols_cat = ["device", "traffic_source", "geography", "segment", "category"]
    feature_cols_num = [
        "lifetime_value", "price", "margin_pct",
        "hour_of_day", "day_of_week",
    ]
    target = "purchased"

    X = df[feature_cols_cat + feature_cols_num].copy()
    y = df[target].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Preprocessor
    preproc = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), feature_cols_cat),
            ("num", StandardScaler(), feature_cols_num),
        ]
    )

    print("\n--- Logistic Regression ---")
    logreg = Pipeline([
        ("preproc", preproc),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    logreg.fit(X_train, y_train)
    proba_lr = logreg.predict_proba(X_test)[:, 1]
    auc_lr = roc_auc_score(y_test, proba_lr)
    ap_lr = average_precision_score(y_test, proba_lr)
    print(f"  ROC AUC: {auc_lr:.4f}")
    print(f"  Avg precision: {ap_lr:.4f}")
    joblib.dump(logreg, MODELS_DIR / "logreg.joblib")

    # XGBoost - need to encode separately for SHAP simplicity
    print("\n--- XGBoost ---")
    X_train_enc = pd.get_dummies(X_train, columns=feature_cols_cat, drop_first=False)
    X_test_enc = pd.get_dummies(X_test, columns=feature_cols_cat, drop_first=False)
    X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train_enc, y_train)
    proba_xgb = xgb_model.predict_proba(X_test_enc)[:, 1]
    auc_xgb = roc_auc_score(y_test, proba_xgb)
    ap_xgb = average_precision_score(y_test, proba_xgb)
    print(f"  ROC AUC: {auc_xgb:.4f}")
    print(f"  Avg precision: {ap_xgb:.4f}")
    joblib.dump(xgb_model, MODELS_DIR / "xgb.joblib")
    joblib.dump(list(X_train_enc.columns), MODELS_DIR / "xgb_features.joblib")

    # SHAP analysis on a sample
    print("\n--- SHAP feature importance (top 15) ---")
    sample = X_test_enc.sample(n=min(2000, len(X_test_enc)), random_state=42)
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(sample)
    mean_abs_shap = pd.DataFrame({
        "feature": sample.columns,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    print(mean_abs_shap.head(15).to_string(index=False))
    mean_abs_shap.to_csv(EXPORTS_DIR / "shap_importance.csv", index=False)

    # Save predictions on test set for the dashboard live-scoring page
    test_predictions = X_test.copy()
    test_predictions["actual_purchase"] = y_test.values
    test_predictions["prob_logreg"] = proba_lr
    test_predictions["prob_xgb"] = proba_xgb
    test_predictions.to_parquet(EXPORTS_DIR / "test_predictions.parquet")

    print(f"\nModels saved to: {MODELS_DIR}")
    print(f"Exports saved to: {EXPORTS_DIR}")
    return {"logreg_auc": auc_lr, "xgb_auc": auc_xgb}


def main():
    print("Building session features ...")
    df = build_session_features()
    train_models(df)


if __name__ == "__main__":
    main()
