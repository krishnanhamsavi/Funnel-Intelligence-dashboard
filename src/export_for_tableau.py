"""
Export pre-aggregated CSVs for Tableau (or any BI tool).

Produces a clean set of CSVs in exports/ that are easy to drop into Tableau
without needing to run any Python or query DuckDB.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from funnel_metrics import (
    compute_overall_funnel,
    compute_segmented_funnel,
    compute_time_between_stages,
    compute_daily_conversion,
    compute_cohort_funnel,
)

EXPORTS_DIR = PROJECT_ROOT / "exports"
EXPORTS_DIR.mkdir(exist_ok=True)


def main():
    print("Exporting CSVs for Tableau ...")

    # 1. Overall funnel
    overall = compute_overall_funnel()
    overall.to_csv(EXPORTS_DIR / "tableau_overall_funnel.csv", index=False)
    print(f"  tableau_overall_funnel.csv ({len(overall)} rows)")

    # 2. Funnel by each dimension
    for dim in ["device", "traffic_source", "geography", "segment"]:
        df = compute_segmented_funnel(dim)
        df.to_csv(EXPORTS_DIR / f"tableau_funnel_by_{dim}.csv", index=False)
        print(f"  tableau_funnel_by_{dim}.csv ({len(df)} rows)")

    # 3. Time between stages
    t = compute_time_between_stages()
    t.to_csv(EXPORTS_DIR / "tableau_time_between_stages.csv", index=False)
    print(f"  tableau_time_between_stages.csv ({len(t)} rows)")

    # 4. Cohort funnel
    cohort = compute_cohort_funnel()
    cohort.to_csv(EXPORTS_DIR / "tableau_cohort_funnel.csv", index=False)
    print(f"  tableau_cohort_funnel.csv ({len(cohort)} rows)")

    # 5. Daily conversion for each stage transition
    pairs = [
        ("visit", "product_view"),
        ("product_view", "add_to_cart"),
        ("add_to_cart", "checkout_start"),
        ("checkout_start", "payment_info"),
        ("payment_info", "purchase"),
    ]
    all_daily = []
    for a, b in pairs:
        df = compute_daily_conversion(a, b)
        df["stage_from"] = a
        df["stage_to"] = b
        all_daily.append(df)
    import pandas as pd
    combined = pd.concat(all_daily, ignore_index=True)
    combined.to_csv(EXPORTS_DIR / "tableau_daily_conversion.csv", index=False)
    print(f"  tableau_daily_conversion.csv ({len(combined)} rows)")

    print(f"\nAll exports written to: {EXPORTS_DIR}")


if __name__ == "__main__":
    main()
