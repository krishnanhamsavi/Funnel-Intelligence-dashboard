"""
Synthetic e-commerce event data generator.

Produces a realistic event log spanning 6 months with ~50K users and ~1M events.
The funnel has 7 stages:
    1. visit
    2. product_view
    3. add_to_cart
    4. checkout_start
    5. payment_info
    6. purchase
    7. repeat_purchase  (within 30 days of first purchase)

The generator embeds intentional patterns so the analytics layers find real signal:
    - Mobile users drop more at payment_info than desktop users
    - Paid social traffic converts worse than organic on high-priced products
    - A simulated "incident week" causes a conversion dip on a specific stage
    - Returning customers convert faster and at higher rates
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

RNG = np.random.default_rng(42)

# Configuration
N_USERS = 50_000
START_DATE = datetime(2025, 9, 1)
END_DATE = datetime(2026, 2, 28)
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICES = ["desktop", "mobile", "tablet"]
DEVICE_WEIGHTS = [0.45, 0.48, 0.07]

TRAFFIC_SOURCES = ["organic_search", "paid_search", "paid_social", "email", "direct", "referral"]
TRAFFIC_WEIGHTS = [0.30, 0.20, 0.18, 0.12, 0.15, 0.05]

GEOGRAPHIES = ["US_West", "US_East", "US_Central", "EU", "APAC", "LATAM"]
GEO_WEIGHTS = [0.25, 0.30, 0.15, 0.18, 0.08, 0.04]

CATEGORIES = ["electronics", "apparel", "home", "beauty", "sports", "books"]
CATEGORY_PRICE_RANGES = {
    "electronics": (40, 800),
    "apparel": (15, 200),
    "home": (20, 400),
    "beauty": (8, 120),
    "sports": (25, 350),
    "books": (5, 60),
}

SEGMENTS = ["new", "returning", "loyal"]
SEGMENT_WEIGHTS = [0.55, 0.30, 0.15]


def build_products(n_products: int = 500) -> pd.DataFrame:
    rows = []
    for pid in range(1, n_products + 1):
        category = RNG.choice(CATEGORIES)
        low, high = CATEGORY_PRICE_RANGES[category]
        price = round(RNG.uniform(low, high), 2)
        margin_pct = RNG.uniform(0.15, 0.55)
        rows.append({
            "product_id": f"P{pid:05d}",
            "category": category,
            "price": price,
            "margin_pct": round(margin_pct, 3),
        })
    return pd.DataFrame(rows)


def build_users(n_users: int) -> pd.DataFrame:
    rows = []
    for uid in range(1, n_users + 1):
        signup_offset_days = RNG.integers(0, (END_DATE - START_DATE).days)
        signup_date = START_DATE + timedelta(days=int(signup_offset_days))
        segment = RNG.choice(SEGMENTS, p=SEGMENT_WEIGHTS)
        ltv = {
            "new": RNG.uniform(0, 50),
            "returning": RNG.uniform(50, 400),
            "loyal": RNG.uniform(400, 2500),
        }[segment]
        rows.append({
            "user_id": f"U{uid:06d}",
            "signup_date": signup_date.date(),
            "segment": segment,
            "lifetime_value": round(ltv, 2),
        })
    return pd.DataFrame(rows)


def get_stage_progression_probs(device: str, traffic_source: str, segment: str,
                                 product_price: float, in_incident_week: bool) -> dict:
    """
    Probability of advancing from each stage to the next.
    Embeds realistic behavioral patterns and biases.
    """
    # Base conversion rates between consecutive stages
    base = {
        "visit_to_view": 0.65,
        "view_to_cart": 0.22,
        "cart_to_checkout": 0.55,
        "checkout_to_payment": 0.70,
        "payment_to_purchase": 0.78,
        "purchase_to_repeat": 0.18,
    }

    # Device effects
    if device == "mobile":
        base["checkout_to_payment"] *= 0.85
        base["payment_to_purchase"] *= 0.80  # mobile payment friction
    elif device == "tablet":
        base["payment_to_purchase"] *= 0.92

    # Traffic source effects
    if traffic_source == "paid_social":
        base["view_to_cart"] *= 0.85  # impulse traffic, less commitment
        if product_price > 200:
            base["payment_to_purchase"] *= 0.70  # sticker shock
    elif traffic_source == "email":
        base["visit_to_view"] *= 1.15
        base["view_to_cart"] *= 1.20  # warm audience
    elif traffic_source == "organic_search":
        base["view_to_cart"] *= 1.05

    # Segment effects
    if segment == "loyal":
        for k in base:
            base[k] *= 1.25
    elif segment == "returning":
        for k in base:
            base[k] *= 1.10

    # Incident week: payment processor issues hit mobile especially hard
    if in_incident_week and device == "mobile":
        base["payment_to_purchase"] *= 0.45

    # Cap probabilities at 0.97
    return {k: min(v, 0.97) for k, v in base.items()}


def generate_session_events(user_row, product_row, session_start: datetime,
                              in_incident_week: bool) -> list:
    """Generate the chain of events for a single session."""
    device = RNG.choice(DEVICES, p=DEVICE_WEIGHTS)
    traffic_source = RNG.choice(TRAFFIC_SOURCES, p=TRAFFIC_WEIGHTS)
    geography = RNG.choice(GEOGRAPHIES, p=GEO_WEIGHTS)

    probs = get_stage_progression_probs(
        device, traffic_source, user_row["segment"],
        product_row["price"], in_incident_week
    )

    session_id = f"S{RNG.integers(10**9, 10**10)}"
    events = []
    current_time = session_start

    # Stage 1: visit (always happens)
    events.append({
        "user_id": user_row["user_id"],
        "session_id": session_id,
        "event_type": "visit",
        "timestamp": current_time,
        "product_id": None,
        "device": device,
        "traffic_source": traffic_source,
        "geography": geography,
    })

    # Stage 2: product_view
    if RNG.random() > probs["visit_to_view"]:
        return events
    current_time += timedelta(seconds=int(RNG.integers(5, 90)))
    events.append({
        "user_id": user_row["user_id"],
        "session_id": session_id,
        "event_type": "product_view",
        "timestamp": current_time,
        "product_id": product_row["product_id"],
        "device": device,
        "traffic_source": traffic_source,
        "geography": geography,
    })

    # Stage 3: add_to_cart
    if RNG.random() > probs["view_to_cart"]:
        return events
    current_time += timedelta(seconds=int(RNG.integers(20, 300)))
    events.append({
        "user_id": user_row["user_id"],
        "session_id": session_id,
        "event_type": "add_to_cart",
        "timestamp": current_time,
        "product_id": product_row["product_id"],
        "device": device,
        "traffic_source": traffic_source,
        "geography": geography,
    })

    # Stage 4: checkout_start
    if RNG.random() > probs["cart_to_checkout"]:
        return events
    current_time += timedelta(seconds=int(RNG.integers(10, 600)))
    events.append({
        "user_id": user_row["user_id"],
        "session_id": session_id,
        "event_type": "checkout_start",
        "timestamp": current_time,
        "product_id": product_row["product_id"],
        "device": device,
        "traffic_source": traffic_source,
        "geography": geography,
    })

    # Stage 5: payment_info
    if RNG.random() > probs["checkout_to_payment"]:
        return events
    current_time += timedelta(seconds=int(RNG.integers(20, 240)))
    events.append({
        "user_id": user_row["user_id"],
        "session_id": session_id,
        "event_type": "payment_info",
        "timestamp": current_time,
        "product_id": product_row["product_id"],
        "device": device,
        "traffic_source": traffic_source,
        "geography": geography,
    })

    # Stage 6: purchase
    if RNG.random() > probs["payment_to_purchase"]:
        return events
    current_time += timedelta(seconds=int(RNG.integers(15, 180)))
    events.append({
        "user_id": user_row["user_id"],
        "session_id": session_id,
        "event_type": "purchase",
        "timestamp": current_time,
        "product_id": product_row["product_id"],
        "device": device,
        "traffic_source": traffic_source,
        "geography": geography,
    })

    # Stage 7: repeat_purchase (handled in a separate post-pass)
    return events


def main():
    print("Generating products and users ...")
    products = build_products()
    users = build_users(N_USERS)
    products.to_csv(OUTPUT_DIR / "products.csv", index=False)
    users.to_csv(OUTPUT_DIR / "users.csv", index=False)
    print(f"  products: {len(products)}")
    print(f"  users:    {len(users)}")

    # Define incident week (synthetic outage in mid-December)
    incident_start = datetime(2025, 12, 15)
    incident_end = datetime(2025, 12, 21)

    print("Generating sessions and events ...")
    all_events = []
    user_records = users.to_dict("records")
    product_records = products.to_dict("records")

    # Each user gets a variable number of sessions based on segment
    sessions_by_segment = {"new": (1, 4), "returning": (2, 8), "loyal": (4, 15)}

    total_days = (END_DATE - START_DATE).days

    for i, user in enumerate(user_records):
        if i % 5000 == 0 and i > 0:
            print(f"  processed {i:,} users, {len(all_events):,} events so far")
        n_sessions_low, n_sessions_high = sessions_by_segment[user["segment"]]
        n_sessions = RNG.integers(n_sessions_low, n_sessions_high + 1)

        signup_dt = datetime.combine(user["signup_date"], datetime.min.time())
        earliest = max(signup_dt, START_DATE)

        for _ in range(n_sessions):
            days_offset = RNG.integers(0, max(1, (END_DATE - earliest).days))
            session_date = earliest + timedelta(days=int(days_offset))
            # Skew sessions toward business hours
            hour = int(np.clip(RNG.normal(14, 4), 0, 23))
            minute = int(RNG.integers(0, 60))
            session_start = session_date.replace(hour=hour, minute=minute, second=0, microsecond=0)

            if session_start > END_DATE:
                continue

            in_incident = incident_start <= session_start <= incident_end
            product = product_records[RNG.integers(0, len(product_records))]

            events = generate_session_events(user, product, session_start, in_incident)
            all_events.extend(events)

    events_df = pd.DataFrame(all_events)
    print(f"  total raw events: {len(events_df):,}")

    # Generate repeat_purchase events
    print("Computing repeat purchases ...")
    purchases = events_df[events_df["event_type"] == "purchase"].copy()
    first_purchase = purchases.sort_values("timestamp").groupby("user_id").first().reset_index()

    repeat_rows = []
    for _, fp in first_purchase.iterrows():
        # 18% baseline chance of a repeat purchase within 30 days
        repeat_prob = 0.18
        user_seg = users.loc[users["user_id"] == fp["user_id"], "segment"].iloc[0]
        if user_seg == "loyal":
            repeat_prob = 0.55
        elif user_seg == "returning":
            repeat_prob = 0.30

        if RNG.random() < repeat_prob:
            days_later = int(RNG.integers(2, 30))
            repeat_time = fp["timestamp"] + timedelta(days=days_later)
            if repeat_time <= END_DATE:
                product = product_records[RNG.integers(0, len(product_records))]
                repeat_rows.append({
                    "user_id": fp["user_id"],
                    "session_id": f"S{RNG.integers(10**9, 10**10)}",
                    "event_type": "repeat_purchase",
                    "timestamp": repeat_time,
                    "product_id": product["product_id"],
                    "device": fp["device"],
                    "traffic_source": fp["traffic_source"],
                    "geography": fp["geography"],
                })
    if repeat_rows:
        events_df = pd.concat([events_df, pd.DataFrame(repeat_rows)], ignore_index=True)

    events_df = events_df.sort_values("timestamp").reset_index(drop=True)
    events_df.to_parquet(OUTPUT_DIR / "events.parquet", index=False)
    print(f"  final events: {len(events_df):,} (with {len(repeat_rows):,} repeat purchases)")
    print(f"\nFiles written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
