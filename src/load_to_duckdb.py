"""
Load generated CSV/Parquet data into a DuckDB database.

DuckDB is used because it is fast, file-based, and free, perfect for analytics
work that does not need a server. The whole funnel project queries this single
file: data/funnel.duckdb
"""

import duckdb
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "funnel.duckdb"


def main():
    if DB_PATH.exists():
        DB_PATH.unlink()

    con = duckdb.connect(str(DB_PATH))

    print("Loading users ...")
    con.execute(f"""
        CREATE TABLE users AS
        SELECT * FROM read_csv_auto('{DATA_DIR / "users.csv"}')
    """)

    print("Loading products ...")
    con.execute(f"""
        CREATE TABLE products AS
        SELECT * FROM read_csv_auto('{DATA_DIR / "products.csv"}')
    """)

    print("Loading events ...")
    con.execute(f"""
        CREATE TABLE events AS
        SELECT * FROM read_parquet('{DATA_DIR / "events.parquet"}')
    """)

    # Useful indexes for performance
    print("Creating indexes ...")
    con.execute("CREATE INDEX idx_events_user ON events(user_id)")
    con.execute("CREATE INDEX idx_events_session ON events(session_id)")
    con.execute("CREATE INDEX idx_events_type ON events(event_type)")
    con.execute("CREATE INDEX idx_events_time ON events(timestamp)")

    # Sanity check
    print("\nRow counts:")
    for table in ["users", "products", "events"]:
        count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table}: {count:,}")

    print("\nEvent type breakdown:")
    rows = con.execute("""
        SELECT event_type, COUNT(*) AS n
        FROM events
        GROUP BY event_type
        ORDER BY n DESC
    """).fetchall()
    for et, n in rows:
        print(f"  {et}: {n:,}")

    con.close()
    print(f"\nDatabase ready at: {DB_PATH}")


if __name__ == "__main__":
    main()
