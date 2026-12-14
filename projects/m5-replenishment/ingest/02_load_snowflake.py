"""Phase 2, step 2: load the Parquet files into Snowflake RAW and reconcile.

What it does
  1. Connects as the dbt service user with your key pair, reusing
     ~/.dbt/profiles.yml so credentials live in exactly one place.
  2. Creates the RAW tables (sql/02_raw_tables.sql) if they don't exist.
  3. Clears the stage, uploads (PUT) the Parquet files, then truncates and
     reloads each table (COPY INTO). Re-running gives the same result.
  4. Reconciles Snowflake row counts and a sales checksum against the local
     manifest, and records the result in RAW.LOAD_AUDIT.
  5. Suspends the warehouse so it stops using credits.

Run from the repo root:  python ingest/02_load_snowflake.py
"""
from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path

import snowflake.connector
import yaml
from cryptography.hazmat.primitives import serialization

ROOT = Path(__file__).resolve().parents[1]
PARQUET_DIR = ROOT / "data" / "parquet"
DDL_PATH = ROOT / "sql" / "02_raw_tables.sql"
PROFILE_PATH = Path.home() / ".dbt" / "profiles.yml"
STAGE = "@M5.RAW.STG_M5"

# Target column list and the matching Parquet field extraction, per table.
TABLES = {
    "sales_long": {
        "stage_dir": "sales",
        "pattern": r".*sales_long_.*[.]parquet",
        "columns": ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d", "sales"],
        "casts": ["VARCHAR"] * 7 + ["NUMBER(10,0)"],
        "checksum_sql": "SELECT SUM(sales) FROM M5.RAW.SALES_LONG",
    },
    "calendar": {
        "stage_dir": "calendar",
        "pattern": r".*calendar[.]parquet",
        "columns": ["date", "wm_yr_wk", "weekday", "wday", "month", "year", "d",
                    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
                    "snap_CA", "snap_TX", "snap_WI"],
        "casts": ["DATE", "NUMBER(10,0)", "VARCHAR", "NUMBER(2,0)", "NUMBER(2,0)", "NUMBER(4,0)",
                  "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR",
                  "NUMBER(1,0)", "NUMBER(1,0)", "NUMBER(1,0)"],
        "checksum_sql": None,
    },
    "sell_prices": {
        "stage_dir": "sell_prices",
        "pattern": r".*sell_prices[.]parquet",
        "columns": ["store_id", "item_id", "wm_yr_wk", "sell_price"],
        "casts": ["VARCHAR", "VARCHAR", "NUMBER(10,0)", "FLOAT"],
        "checksum_sql": None,
    },
}


def connect() -> snowflake.connector.SnowflakeConnection:
    if not PROFILE_PATH.exists():
        sys.exit(f"{PROFILE_PATH} not found. Finish Phase 1 Part E first.")
    cfg = yaml.safe_load(PROFILE_PATH.read_text())["dbt_m5"]["outputs"]["dev"]
    key_path = Path(cfg["private_key_path"]).expanduser()
    private_key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
    key_der = private_key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    return snowflake.connector.connect(
        account=cfg["account"],
        user=cfg["user"],
        private_key=key_der,
        role=cfg["role"],
        warehouse=cfg["warehouse"],
        database=cfg["database"],
        schema="RAW",
        session_parameters={"QUERY_TAG": "m5_phase2_ingest"},
    )


def main() -> None:
    t0 = time.time()
    manifest_path = PARQUET_DIR / "_manifest.json"
    if not manifest_path.exists():
        sys.exit("No manifest found. Run ingest/01_build_local_duckdb.py first.")
    manifest = json.loads(manifest_path.read_text())["tables"]
    run_id = time.strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]

    conn = connect()
    cur = conn.cursor()
    all_ok = True
    try:
        print("Creating RAW tables if needed ...")
        for _ in conn.execute_string(DDL_PATH.read_text()):
            pass

        for table, spec in TABLES.items():
            info = manifest[table]
            stage_path = f"{STAGE}/{spec['stage_dir']}/"
            print(f"\n[{table}] uploading {len(info['files'])} file(s) ...")
            cur.execute(f"REMOVE {stage_path}")
            for name in info["files"]:
                local = (PARQUET_DIR / name).resolve().as_posix()
                cur.execute(f"PUT 'file://{local}' {stage_path} AUTO_COMPRESS = FALSE OVERWRITE = TRUE")

            print(f"[{table}] truncating and loading ...")
            cols = ", ".join(spec["columns"]).lower()
            selects = ", ".join(f"$1:{c}::{t}" for c, t in zip(spec["columns"], spec["casts"]))
            cur.execute(f"TRUNCATE TABLE M5.RAW.{table.upper()}")
            cur.execute(f"""
                COPY INTO M5.RAW.{table.upper()} ({cols}, _source_file, _loaded_at)
                FROM (
                    SELECT {selects}, METADATA$FILENAME, CURRENT_TIMESTAMP()
                    FROM {stage_path}
                )
                FILE_FORMAT = (FORMAT_NAME = 'M5.RAW.FF_PARQUET')
                PATTERN = '{spec['pattern']}'
                FORCE = TRUE
                ON_ERROR = ABORT_STATEMENT
            """)
            files_loaded = len(cur.fetchall())

            rows_loaded = cur.execute(f"SELECT COUNT(*) FROM M5.RAW.{table.upper()}").fetchone()[0]
            checksum_expected = info.get("checksum_sum_sales")
            checksum_loaded = (
                cur.execute(spec["checksum_sql"]).fetchone()[0] if spec["checksum_sql"] else None
            )
            ok = rows_loaded == info["rows"] and checksum_loaded == checksum_expected
            all_ok &= ok
            status = "PASS" if ok else "FAIL"

            cur.execute(
                """INSERT INTO M5.RAW.LOAD_AUDIT
                   (run_id, table_name, files_loaded, rows_expected, rows_loaded,
                    checksum_expected, checksum_loaded, status)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (run_id, table, files_loaded, info["rows"], rows_loaded,
                 checksum_expected, checksum_loaded, status),
            )
            extra = f", sum(sales) {checksum_loaded:,} vs {checksum_expected:,}" if checksum_expected else ""
            print(f"[{table}] {status}: {rows_loaded:,} rows vs {info['rows']:,} expected{extra}")
    finally:
        try:
            cur.execute("ALTER WAREHOUSE WH_M5_XS SUSPEND")
        except snowflake.connector.errors.ProgrammingError:
            pass  # already suspended
        conn.close()

    print(f"\nRun id: {run_id}   ({time.time() - t0:,.0f}s)")
    print("ALL TABLES RECONCILED" if all_ok else "RECONCILIATION FAILED: send me the output above")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
