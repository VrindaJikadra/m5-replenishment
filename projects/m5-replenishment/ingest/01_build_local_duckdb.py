"""Phase 2, step 1: land the M5 CSVs into a local DuckDB file and export Parquet.

What it does
  1. Reads the three Kaggle CSVs with explicit types (no silent type guessing).
  2. Reshapes the 1,947-column sales file from wide (one column per day) to
     long (one row per item-store-day). This is the ONLY change made to the
     source: no filtering, no business logic. That lives in dbt.
  3. Saves everything to data/m5.duckdb (schema `raw`). This file is the
     post-trial fallback warehouse for dbt-duckdb in Phase 3.
  4. Exports Parquet files for Snowflake (one sales file per store) plus a
     manifest with row counts and a sales checksum for load reconciliation.

Run from the repo root:  python ingest/01_build_local_duckdb.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PARQUET_DIR = ROOT / "data" / "parquet"
DB_PATH = ROOT / "data" / "m5.duckdb"

EXPECTED_ROWS = {
    "sales_long": 30_490 * 1_941,  # 59,181,090
    "calendar": 1_969,
    "sell_prices": 6_841_121,
}

CALENDAR_TYPES = {
    "date": "DATE", "wm_yr_wk": "INTEGER", "weekday": "VARCHAR", "wday": "INTEGER",
    "month": "INTEGER", "year": "INTEGER", "d": "VARCHAR",
    "event_name_1": "VARCHAR", "event_type_1": "VARCHAR",
    "event_name_2": "VARCHAR", "event_type_2": "VARCHAR",
    "snap_CA": "INTEGER", "snap_TX": "INTEGER", "snap_WI": "INTEGER",
}
PRICE_TYPES = {"store_id": "VARCHAR", "item_id": "VARCHAR", "wm_yr_wk": "INTEGER", "sell_price": "DOUBLE"}


def csv(name: str) -> str:
    path = RAW_DIR / name
    if not path.exists():
        sys.exit(f"Missing {path}. Run Phase 1 Part C first.")
    return path.as_posix()


def duck_types(types: dict[str, str]) -> str:
    return "{" + ", ".join(f"'{k}': '{v}'" for k, v in types.items()) + "}"


def main() -> None:
    t0 = time.time()
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    for old in PARQUET_DIR.glob("*.parquet"):
        old.unlink()

    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE SCHEMA IF NOT EXISTS raw")

    print("Loading calendar ...")
    con.execute(f"""
        CREATE OR REPLACE TABLE raw.calendar AS
        SELECT * FROM read_csv('{csv("calendar.csv")}', header = true,
                               columns = {duck_types(CALENDAR_TYPES)})
    """)

    print("Loading sell_prices ...")
    con.execute(f"""
        CREATE OR REPLACE TABLE raw.sell_prices AS
        SELECT * FROM read_csv('{csv("sell_prices.csv")}', header = true,
                               columns = {duck_types(PRICE_TYPES)})
    """)

    print("Unpivoting sales from wide to long (about 1-3 minutes) ...")
    con.execute(f"""
        CREATE OR REPLACE TABLE raw.sales_long AS
        SELECT id, item_id, dept_id, cat_id, store_id, state_id,
               d, CAST(sales AS INTEGER) AS sales
        FROM (
            UNPIVOT (SELECT * FROM read_csv('{csv("sales_train_evaluation.csv")}',
                                            header = true, sample_size = -1))
            ON COLUMNS('^d_[0-9]+$')
            INTO NAME d VALUE sales
        )
    """)

    # ---- Validate before exporting anything -------------------------------
    ok = True
    counts = {}
    for table, expected in EXPECTED_ROWS.items():
        n = con.execute(f"SELECT count(*) FROM raw.{table}").fetchone()[0]
        counts[table] = n
        flag = "OK      " if n == expected else "MISMATCH"
        ok &= n == expected
        print(f"  {flag} raw.{table:<12} {n:>12,} rows (expected {expected:,})")

    nulls = con.execute("SELECT count(*) FROM raw.sales_long WHERE sales IS NULL OR sales < 0").fetchone()[0]
    print(f"  {'OK      ' if nulls == 0 else 'PROBLEM '} null/negative sales rows: {nulls:,}")
    ok &= nulls == 0

    # ---- Export Parquet for Snowflake ---------------------------------------
    print("Exporting Parquet ...")
    manifest: dict = {"tables": {}}

    stores = [r[0] for r in con.execute("SELECT DISTINCT store_id FROM raw.sales_long ORDER BY 1").fetchall()]
    sales_files = []
    for store in stores:
        if not re.fullmatch(r"[A-Z]{2}_[0-9]+", store):
            sys.exit(f"Unexpected store_id {store!r}; refusing to build a file name from it.")
        out = PARQUET_DIR / f"sales_long_{store}.parquet"
        con.execute(f"""
            COPY (SELECT * FROM raw.sales_long WHERE store_id = '{store}' ORDER BY id, d)
            TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION SNAPPY)
        """)
        sales_files.append(out.name)

    for table in ("calendar", "sell_prices"):
        out = PARQUET_DIR / f"{table}.parquet"
        con.execute(f"COPY raw.{table} TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION SNAPPY)")

    manifest["tables"]["sales_long"] = {
        "files": sales_files,
        "rows": counts["sales_long"],
        "checksum_sum_sales": con.execute("SELECT sum(sales) FROM raw.sales_long").fetchone()[0],
    }
    manifest["tables"]["calendar"] = {"files": ["calendar.parquet"], "rows": counts["calendar"]}
    manifest["tables"]["sell_prices"] = {"files": ["sell_prices.parquet"], "rows": counts["sell_prices"]}
    (PARQUET_DIR / "_manifest.json").write_text(json.dumps(manifest, indent=2))
    con.close()

    size_mb = sum(p.stat().st_size for p in PARQUET_DIR.glob("*.parquet")) / 1e6
    print(f"\nWrote {len(sales_files) + 2} Parquet files ({size_mb:,.0f} MB) to {PARQUET_DIR}")
    print(f"Local warehouse: {DB_PATH}")
    print(f"Done in {time.time() - t0:,.0f}s")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED: send me the output above")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
