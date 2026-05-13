"""
Funnel metrics computation.

Provides functions to compute:
  - Overall funnel conversion rates
  - Segment-sliced funnels (device, traffic source, geography, segment, etc.)
  - Time between stages
  - Cohort funnels by signup month
  - Daily conversion time series with anomaly flags
  - Two-proportion z-tests for comparing segments

All queries hit the DuckDB database created by load_to_duckdb.py.
"""

from pathlib import Path
import duckdb
import pandas as pd
import numpy as np
from scipy import stats

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "funnel.duckdb"

FUNNEL_STAGES = [
    "visit",
    "product_view",
    "add_to_cart",
    "checkout_start",
    "payment_info",
    "purchase",
    "repeat_purchase",
]


def get_connection():
    return duckdb.connect(str(DB_PATH), read_only=True)


def compute_overall_funnel(filters: dict | None = None) -> pd.DataFrame:
    """
    Compute the overall funnel: number of unique users reaching each stage,
    conversion rate from previous stage, and overall conversion from stage 1.

    filters dict can include: device, traffic_source, geography, segment,
    date_start, date_end, category.
    """
    where_clauses = ["1=1"]
    if filters:
        if filters.get("device"):
            where_clauses.append(f"e.device = '{filters['device']}'")
        if filters.get("traffic_source"):
            where_clauses.append(f"e.traffic_source = '{filters['traffic_source']}'")
        if filters.get("geography"):
            where_clauses.append(f"e.geography = '{filters['geography']}'")
        if filters.get("date_start"):
            where_clauses.append(f"e.timestamp >= '{filters['date_start']}'")
        if filters.get("date_end"):
            where_clauses.append(f"e.timestamp <= '{filters['date_end']}'")

    join_clauses = ""
    if filters and filters.get("segment"):
        join_clauses += " JOIN users u ON e.user_id = u.user_id"
        where_clauses.append(f"u.segment = '{filters['segment']}'")
    if filters and filters.get("category"):
        join_clauses += " LEFT JOIN products p ON e.product_id = p.product_id"
        where_clauses.append(f"p.category = '{filters['category']}'")

    where_sql = " AND ".join(where_clauses)

    query = f"""
        SELECT e.event_type, COUNT(DISTINCT e.user_id) AS users
        FROM events e
        {join_clauses}
        WHERE {where_sql}
        GROUP BY e.event_type
    """

    con = get_connection()
    df = con.execute(query).df()
    con.close()

    counts = dict(zip(df["event_type"], df["users"]))
    rows = []
    top = counts.get("visit", 0)
    prev = top
    for stage in FUNNEL_STAGES:
        n = counts.get(stage, 0)
        step_rate = (n / prev) if prev > 0 else 0
        overall_rate = (n / top) if top > 0 else 0
        rows.append({
            "stage": stage,
            "users": n,
            "step_conversion": round(step_rate, 4),
            "overall_conversion": round(overall_rate, 4),
            "drop_off": prev - n if prev > 0 else 0,
        })
        prev = n
    return pd.DataFrame(rows)


def compute_segmented_funnel(dimension: str) -> pd.DataFrame:
    """
    Compute funnel split by a single dimension (device, traffic_source,
    geography, or segment from users table).
    """
    con = get_connection()

    if dimension == "segment":
        query = """
            SELECT u.segment AS dim_value,
                   e.event_type,
                   COUNT(DISTINCT e.user_id) AS users
            FROM events e
            JOIN users u ON e.user_id = u.user_id
            GROUP BY u.segment, e.event_type
        """
    else:
        query = f"""
            SELECT {dimension} AS dim_value,
                   event_type,
                   COUNT(DISTINCT user_id) AS users
            FROM events
            GROUP BY {dimension}, event_type
        """

    df = con.execute(query).df()
    con.close()

    rows = []
    for dim_value in df["dim_value"].unique():
        sub = df[df["dim_value"] == dim_value]
        counts = dict(zip(sub["event_type"], sub["users"]))
        top = counts.get("visit", 0)
        prev = top
        for stage in FUNNEL_STAGES:
            n = counts.get(stage, 0)
            step = n / prev if prev > 0 else 0
            overall = n / top if top > 0 else 0
            rows.append({
                dimension: dim_value,
                "stage": stage,
                "users": n,
                "step_conversion": round(step, 4),
                "overall_conversion": round(overall, 4),
            })
            prev = n
    return pd.DataFrame(rows)


def compute_time_between_stages() -> pd.DataFrame:
    """
    For each pair of consecutive stages, compute the median and p90 elapsed time
    in seconds, looking only at sessions that actually advanced.
    """
    con = get_connection()
    query = """
        WITH session_events AS (
            SELECT session_id, event_type, MIN(timestamp) AS first_ts
            FROM events
            WHERE event_type IN ('visit','product_view','add_to_cart',
                                 'checkout_start','payment_info','purchase')
            GROUP BY session_id, event_type
        )
        SELECT * FROM session_events
    """
    df = con.execute(query).df()
    con.close()

    pivot = df.pivot(index="session_id", columns="event_type", values="first_ts")

    pairs = [
        ("visit", "product_view"),
        ("product_view", "add_to_cart"),
        ("add_to_cart", "checkout_start"),
        ("checkout_start", "payment_info"),
        ("payment_info", "purchase"),
    ]

    rows = []
    for a, b in pairs:
        if a not in pivot.columns or b not in pivot.columns:
            continue
        delta = (pivot[b] - pivot[a]).dropna()
        delta_seconds = delta.dt.total_seconds()
        if len(delta_seconds) == 0:
            continue
        rows.append({
            "from_stage": a,
            "to_stage": b,
            "median_seconds": round(float(delta_seconds.median()), 1),
            "p90_seconds": round(float(delta_seconds.quantile(0.90)), 1),
            "n_sessions": int(len(delta_seconds)),
        })
    return pd.DataFrame(rows)


def compute_daily_conversion(stage_from: str, stage_to: str) -> pd.DataFrame:
    """
    Daily conversion rate from one stage to the next, with rolling baseline
    and z-score for anomaly flagging.
    """
    con = get_connection()
    query = f"""
        WITH daily_users AS (
            SELECT DATE_TRUNC('day', timestamp) AS day,
                   event_type,
                   COUNT(DISTINCT user_id) AS users
            FROM events
            WHERE event_type IN ('{stage_from}','{stage_to}')
            GROUP BY day, event_type
        )
        SELECT day,
               MAX(CASE WHEN event_type='{stage_from}' THEN users END) AS from_users,
               MAX(CASE WHEN event_type='{stage_to}' THEN users END) AS to_users
        FROM daily_users
        GROUP BY day
        ORDER BY day
    """
    df = con.execute(query).df()
    con.close()

    df["from_users"] = df["from_users"].fillna(0)
    df["to_users"] = df["to_users"].fillna(0)
    df["conversion"] = np.where(
        df["from_users"] > 0,
        df["to_users"] / df["from_users"],
        0
    )

    # 14-day rolling baseline
    df["rolling_mean"] = df["conversion"].rolling(window=14, min_periods=7).mean()
    df["rolling_std"] = df["conversion"].rolling(window=14, min_periods=7).std()
    df["z_score"] = (df["conversion"] - df["rolling_mean"]) / df["rolling_std"]
    df["is_anomaly"] = df["z_score"].abs() > 2

    return df


def two_proportion_z_test(successes_a: int, n_a: int, successes_b: int, n_b: int) -> dict:
    """
    Standard two-proportion z-test. Returns p-value and lift.
    """
    if n_a == 0 or n_b == 0:
        return {"p_value": None, "z": None, "lift": None}

    p_a = successes_a / n_a
    p_b = successes_b / n_b
    p_pool = (successes_a + successes_b) / (n_a + n_b)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    if se == 0:
        return {"p_value": None, "z": None, "lift": p_b - p_a}
    z = (p_b - p_a) / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    return {
        "p_value": round(float(p_value), 5),
        "z": round(float(z), 3),
        "lift": round(float(p_b - p_a), 4),
        "rate_a": round(float(p_a), 4),
        "rate_b": round(float(p_b), 4),
    }


def compute_cohort_funnel() -> pd.DataFrame:
    """
    Funnel conversion by user signup month cohort.
    """
    con = get_connection()
    query = """
        SELECT DATE_TRUNC('month', u.signup_date) AS cohort,
               e.event_type,
               COUNT(DISTINCT e.user_id) AS users
        FROM events e
        JOIN users u ON e.user_id = u.user_id
        GROUP BY cohort, e.event_type
        ORDER BY cohort
    """
    df = con.execute(query).df()
    con.close()

    rows = []
    for cohort in df["cohort"].unique():
        sub = df[df["cohort"] == cohort]
        counts = dict(zip(sub["event_type"], sub["users"]))
        top = counts.get("visit", 0)
        for stage in FUNNEL_STAGES:
            n = counts.get(stage, 0)
            rows.append({
                "cohort": cohort,
                "stage": stage,
                "users": n,
                "overall_conversion": round(n / top, 4) if top > 0 else 0,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("=== Overall funnel ===")
    print(compute_overall_funnel().to_string(index=False))

    print("\n=== Funnel by device ===")
    print(compute_segmented_funnel("device").to_string(index=False))

    print("\n=== Time between stages (seconds) ===")
    print(compute_time_between_stages().to_string(index=False))

    print("\n=== Mobile vs desktop payment_info -> purchase ===")
    con = get_connection()
    mobile_pay = con.execute("""
        SELECT COUNT(DISTINCT user_id) FROM events
        WHERE event_type='payment_info' AND device='mobile'
    """).fetchone()[0]
    mobile_buy = con.execute("""
        SELECT COUNT(DISTINCT user_id) FROM events
        WHERE event_type='purchase' AND device='mobile'
    """).fetchone()[0]
    desk_pay = con.execute("""
        SELECT COUNT(DISTINCT user_id) FROM events
        WHERE event_type='payment_info' AND device='desktop'
    """).fetchone()[0]
    desk_buy = con.execute("""
        SELECT COUNT(DISTINCT user_id) FROM events
        WHERE event_type='purchase' AND device='desktop'
    """).fetchone()[0]
    con.close()

    result = two_proportion_z_test(mobile_buy, mobile_pay, desk_buy, desk_pay)
    print(f"  Mobile rate: {result['rate_a']}, Desktop rate: {result['rate_b']}")
    print(f"  Lift: {result['lift']}, z: {result['z']}, p_value: {result['p_value']}")
