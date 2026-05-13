"""
Streamlit dashboard for the funnel analysis project.

Pages:
    1. Funnel Overview     - top-level funnel + filters + time-between-stage
    2. Segment Deep Dive   - splits by device, traffic, geography, segment
    3. Cohort Analysis     - funnel by signup-month cohorts
    4. Anomaly Feed        - daily conversion with z-score-based anomaly flags
    5. Live Session Scoring - input session details, get purchase probability

Run with:
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib

from funnel_metrics import (
    compute_overall_funnel,
    compute_segmented_funnel,
    compute_time_between_stages,
    compute_daily_conversion,
    compute_cohort_funnel,
    two_proportion_z_test,
    FUNNEL_STAGES,
)

st.set_page_config(
    page_title="Funnel Intelligence",
    page_icon="📊",
    layout="wide",
)

MODELS_DIR = PROJECT_ROOT / "models"
EXPORTS_DIR = PROJECT_ROOT / "exports"


@st.cache_data
def load_overall_funnel(filters_key: str, filters: dict):
    return compute_overall_funnel(filters)


@st.cache_data
def load_segmented(dimension: str):
    return compute_segmented_funnel(dimension)


@st.cache_data
def load_time_between():
    return compute_time_between_stages()


@st.cache_data
def load_daily(stage_from: str, stage_to: str):
    return compute_daily_conversion(stage_from, stage_to)


@st.cache_data
def load_cohort():
    return compute_cohort_funnel()


@st.cache_resource
def load_models():
    try:
        logreg = joblib.load(MODELS_DIR / "logreg.joblib")
        xgb_model = joblib.load(MODELS_DIR / "xgb.joblib")
        xgb_features = joblib.load(MODELS_DIR / "xgb_features.joblib")
        return logreg, xgb_model, xgb_features
    except FileNotFoundError:
        return None, None, None


# ---------------- Sidebar ----------------
st.sidebar.title("📊 Funnel Intelligence")
page = st.sidebar.radio(
    "Page",
    ["Funnel Overview", "Segment Deep Dive", "Cohort Analysis",
     "Anomaly Feed", "Live Session Scoring"]
)

# ---------------- Page 1: Overview ----------------
if page == "Funnel Overview":
    st.title("Funnel Overview")
    st.caption("End-to-end conversion across the 7 stages of the e-commerce journey.")

    with st.expander("Filters", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            device = st.selectbox("Device", ["All", "desktop", "mobile", "tablet"])
        with col2:
            traffic = st.selectbox(
                "Traffic Source",
                ["All", "organic_search", "paid_search", "paid_social",
                 "email", "direct", "referral"]
            )
        with col3:
            geo = st.selectbox(
                "Geography",
                ["All", "US_West", "US_East", "US_Central", "EU", "APAC", "LATAM"]
            )
        with col4:
            segment = st.selectbox("User Segment", ["All", "new", "returning", "loyal"])

    filters = {}
    if device != "All": filters["device"] = device
    if traffic != "All": filters["traffic_source"] = traffic
    if geo != "All": filters["geography"] = geo
    if segment != "All": filters["segment"] = segment

    funnel = load_overall_funnel(str(filters), filters)

    # KPIs
    visit_count = int(funnel.loc[funnel["stage"] == "visit", "users"].iloc[0])
    purchase_count = int(funnel.loc[funnel["stage"] == "purchase", "users"].iloc[0])
    overall_conv = funnel.loc[funnel["stage"] == "purchase", "overall_conversion"].iloc[0]
    repeat_count = int(funnel.loc[funnel["stage"] == "repeat_purchase", "users"].iloc[0])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Visitors", f"{visit_count:,}")
    k2.metric("Purchasers", f"{purchase_count:,}")
    k3.metric("Overall Conversion", f"{overall_conv:.2%}")
    k4.metric("Repeat Purchasers", f"{repeat_count:,}")

    # Funnel chart
    fig = go.Figure(go.Funnel(
        y=funnel["stage"],
        x=funnel["users"],
        textinfo="value+percent initial",
        marker={"color": ["#1f77b4", "#3a8bc4", "#5fa0d2", "#86b6e0",
                          "#a8c8e7", "#c8d9ee", "#e0e8f2"]},
    ))
    fig.update_layout(height=500, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

    # Step-by-step table
    st.subheader("Stage-by-stage detail")
    display = funnel.copy()
    display["step_conversion"] = (display["step_conversion"] * 100).round(2).astype(str) + "%"
    display["overall_conversion"] = (display["overall_conversion"] * 100).round(2).astype(str) + "%"
    display.columns = ["Stage", "Users", "Step Conversion", "Overall Conversion", "Drop-off"]
    st.dataframe(display, use_container_width=True, hide_index=True)

    # Time between stages
    st.subheader("Time between stages (sessions that advanced)")
    t_df = load_time_between()
    t_df["median_minutes"] = (t_df["median_seconds"] / 60).round(2)
    t_df["p90_minutes"] = (t_df["p90_seconds"] / 60).round(2)
    st.dataframe(
        t_df[["from_stage", "to_stage", "median_minutes", "p90_minutes", "n_sessions"]],
        use_container_width=True, hide_index=True
    )


# ---------------- Page 2: Segment Deep Dive ----------------
elif page == "Segment Deep Dive":
    st.title("Segment Deep Dive")
    st.caption("Compare conversion across dimensions and run significance tests.")

    dimension = st.selectbox(
        "Slice by",
        ["device", "traffic_source", "geography", "segment"]
    )
    df = load_segmented(dimension)

    # Stage selector for the comparison chart
    stage_for_chart = st.selectbox(
        "Show overall conversion through stage",
        FUNNEL_STAGES,
        index=5,  # purchase
    )

    sub = df[df["stage"] == stage_for_chart].sort_values("overall_conversion", ascending=False)
    fig = px.bar(
        sub, x=dimension, y="overall_conversion",
        text="overall_conversion",
        title=f"Overall conversion to {stage_for_chart} by {dimension}",
        labels={"overall_conversion": "Conversion rate"},
    )
    fig.update_traces(texttemplate="%{text:.2%}", textposition="outside")
    fig.update_layout(yaxis_tickformat=".0%", height=420)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Full funnel by segment")
    pivot = df.pivot(index="stage", columns=dimension, values="overall_conversion")
    pivot = pivot.reindex(FUNNEL_STAGES)
    st.dataframe(
        (pivot * 100).round(2).astype(str) + "%",
        use_container_width=True
    )

    # Significance test panel
    st.subheader("Significance test: two segments at one stage")
    sig_col1, sig_col2, sig_col3 = st.columns(3)
    with sig_col1:
        seg_a = st.selectbox("Segment A", df[dimension].unique(), key="seg_a")
    with sig_col2:
        seg_b = st.selectbox(
            "Segment B",
            [s for s in df[dimension].unique() if s != seg_a],
            key="seg_b"
        )
    with sig_col3:
        stage_test = st.selectbox(
            "Stage to test (vs visit)",
            FUNNEL_STAGES[1:],
            index=4,  # purchase
            key="stage_test"
        )

    a_visit = int(df[(df[dimension] == seg_a) & (df["stage"] == "visit")]["users"].iloc[0])
    a_to = int(df[(df[dimension] == seg_a) & (df["stage"] == stage_test)]["users"].iloc[0])
    b_visit = int(df[(df[dimension] == seg_b) & (df["stage"] == "visit")]["users"].iloc[0])
    b_to = int(df[(df[dimension] == seg_b) & (df["stage"] == stage_test)]["users"].iloc[0])

    res = two_proportion_z_test(a_to, a_visit, b_to, b_visit)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{seg_a} rate", f"{res['rate_a']:.2%}")
    c2.metric(f"{seg_b} rate", f"{res['rate_b']:.2%}")
    c3.metric("Lift (B − A)", f"{res['lift']:.2%}")
    c4.metric("p value", f"{res['p_value']:.5f}")
    if res["p_value"] is not None and res["p_value"] < 0.05:
        st.success("Difference is statistically significant at the 95% level.")
    else:
        st.info("Difference is not statistically significant at the 95% level.")


# ---------------- Page 3: Cohort Analysis ----------------
elif page == "Cohort Analysis":
    st.title("Cohort Analysis")
    st.caption("How does funnel performance differ by user signup month?")

    df = load_cohort()
    df["cohort_str"] = pd.to_datetime(df["cohort"]).dt.strftime("%Y-%m")

    pivot = df.pivot(index="cohort_str", columns="stage", values="overall_conversion")
    pivot = pivot[FUNNEL_STAGES]

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns,
        y=pivot.index,
        text=(pivot.values * 100).round(1),
        texttemplate="%{text}%",
        colorscale="Blues",
        colorbar=dict(title="Conv. rate", tickformat=".0%"),
    ))
    fig.update_layout(height=500, xaxis_title="Stage", yaxis_title="Cohort (signup month)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cohort table (overall conversion)")
    display_pivot = (pivot * 100).round(2).astype(str) + "%"
    st.dataframe(display_pivot, use_container_width=True)


# ---------------- Page 4: Anomaly Feed ----------------
elif page == "Anomaly Feed":
    st.title("Anomaly Feed")
    st.caption("Daily conversion rates with z-score anomaly flags. "
               "Anomalies are days where conversion deviates more than 2 standard "
               "deviations from the 14-day rolling mean.")

    pair = st.selectbox(
        "Stage transition",
        [
            ("visit", "product_view"),
            ("product_view", "add_to_cart"),
            ("add_to_cart", "checkout_start"),
            ("checkout_start", "payment_info"),
            ("payment_info", "purchase"),
        ],
        format_func=lambda x: f"{x[0]} → {x[1]}",
        index=4,
    )

    df = load_daily(pair[0], pair[1])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["day"], y=df["conversion"],
        mode="lines+markers", name="Daily conversion",
        line=dict(color="#1f77b4"),
    ))
    fig.add_trace(go.Scatter(
        x=df["day"], y=df["rolling_mean"],
        mode="lines", name="14-day rolling mean",
        line=dict(color="#888", dash="dash"),
    ))
    anomalies = df[df["is_anomaly"] == True]
    if len(anomalies) > 0:
        fig.add_trace(go.Scatter(
            x=anomalies["day"], y=anomalies["conversion"],
            mode="markers", name="Anomaly",
            marker=dict(color="red", size=12, symbol="x"),
        ))
    fig.update_layout(
        height=450, yaxis_tickformat=".1%",
        xaxis_title="Date", yaxis_title="Conversion rate",
        title=f"{pair[0]} → {pair[1]} daily conversion",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Anomalies detected ({len(anomalies)})")
    if len(anomalies) > 0:
        display = anomalies[["day", "from_users", "to_users", "conversion",
                             "rolling_mean", "z_score"]].copy()
        display["conversion"] = (display["conversion"] * 100).round(2).astype(str) + "%"
        display["rolling_mean"] = (display["rolling_mean"] * 100).round(2).astype(str) + "%"
        display["z_score"] = display["z_score"].round(2)
        display.columns = ["Date", "From users", "To users", "Conversion",
                           "Rolling mean", "Z-score"]
        st.dataframe(display, use_container_width=True, hide_index=True)
    else:
        st.info("No anomalies detected for this stage transition.")


# ---------------- Page 5: Live Session Scoring ----------------
elif page == "Live Session Scoring":
    st.title("Live Session Scoring")
    st.caption("Predict purchase probability for a hypothetical session using the trained models.")

    logreg, xgb_model, xgb_features = load_models()
    if logreg is None:
        st.error("Models not found. Run `python src/train_models.py` first.")
    else:
        st.subheader("Session inputs")
        col1, col2, col3 = st.columns(3)
        with col1:
            device = st.selectbox("Device", ["desktop", "mobile", "tablet"])
            traffic = st.selectbox(
                "Traffic source",
                ["organic_search", "paid_search", "paid_social",
                 "email", "direct", "referral"]
            )
            geo = st.selectbox(
                "Geography",
                ["US_West", "US_East", "US_Central", "EU", "APAC", "LATAM"]
            )
        with col2:
            segment = st.selectbox("User segment", ["new", "returning", "loyal"])
            ltv = st.number_input("Lifetime value ($)", min_value=0.0, max_value=5000.0,
                                   value=120.0, step=10.0)
            category = st.selectbox(
                "Product category",
                ["electronics", "apparel", "home", "beauty", "sports", "books"]
            )
        with col3:
            price = st.number_input("Product price ($)", min_value=1.0, max_value=2000.0,
                                     value=85.0, step=5.0)
            margin_pct = st.slider("Margin %", 0.10, 0.60, 0.35, 0.01)
            hour = st.slider("Hour of day", 0, 23, 14)
            dow = st.slider("Day of week (0=Sun)", 0, 6, 3)

        if st.button("Score this session", type="primary"):
            row = pd.DataFrame([{
                "device": device,
                "traffic_source": traffic,
                "geography": geo,
                "segment": segment,
                "category": category,
                "lifetime_value": ltv,
                "price": price,
                "margin_pct": margin_pct,
                "hour_of_day": hour,
                "day_of_week": dow,
            }])

            prob_lr = logreg.predict_proba(row)[0, 1]

            row_enc = pd.get_dummies(row, columns=["device", "traffic_source",
                                                    "geography", "segment", "category"])
            row_enc = row_enc.reindex(columns=xgb_features, fill_value=0)
            prob_xgb = xgb_model.predict_proba(row_enc)[0, 1]

            c1, c2 = st.columns(2)
            c1.metric("Logistic Regression", f"{prob_lr:.2%}")
            c2.metric("XGBoost", f"{prob_xgb:.2%}")

            if prob_xgb >= 0.30:
                st.success("High purchase intent — prioritize this session")
            elif prob_xgb >= 0.15:
                st.info("Moderate purchase intent")
            else:
                st.warning("Low purchase intent — consider remarketing")

            # SHAP-style local explanation: top features
            try:
                import shap
                explainer = shap.TreeExplainer(xgb_model)
                shap_values = explainer.shap_values(row_enc)
                contrib = pd.DataFrame({
                    "feature": xgb_features,
                    "value": row_enc.iloc[0].values,
                    "shap": shap_values[0],
                }).sort_values("shap", key=abs, ascending=False).head(8)
                contrib["direction"] = contrib["shap"].apply(
                    lambda x: "↑ raises" if x > 0 else "↓ lowers"
                )
                st.subheader("Top factors driving this prediction")
                st.dataframe(
                    contrib[["feature", "value", "shap", "direction"]].round(4),
                    use_container_width=True, hide_index=True
                )
            except Exception as e:
                st.caption(f"(SHAP explanation unavailable: {e})")
