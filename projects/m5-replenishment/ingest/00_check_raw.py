"""Phase 1 sanity check: confirm the three M5 files downloaded completely.

Run from the repo root:  python ingest/00_check_raw.py
"""
from pathlib import Path
import sys

import duckdb

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# file name: (expected rows, expected columns)
EXPECTED = {
    "calendar.csv": (1_969, 14),
    "sell_prices.csv": (6_841_121, 4),
    "sales_train_evaluation.csv": (30_490, 1_947),
}

con = duckdb.connect()
all_ok = True

for name, (exp_rows, exp_cols) in EXPECTED.items():
    path = RAW / name
    if not path.exists():
        print(f"MISSING  {name}  (expected in {RAW})")
        all_ok = False
        continue
    rel = f"read_csv_auto('{path.as_posix()}', sample_size=-1)"
    n_cols = len(con.execute(f"SELECT * FROM {rel} LIMIT 0").description)
    n_rows = con.execute(f"SELECT count(*) FROM {rel}").fetchone()[0]
    ok = (n_rows, n_cols) == (exp_rows, exp_cols)
    all_ok &= ok
    print(f"{'OK      ' if ok else 'MISMATCH'}  {name:<28} rows={n_rows:>10,}  cols={n_cols:>5,}"
          f"   (expected {exp_rows:,} x {exp_cols:,})")

sales = RAW / "sales_train_evaluation.csv"
if sales.exists():
    n_foods3 = con.execute(
        f"SELECT count(*) FROM read_csv_auto('{sales.as_posix()}') WHERE dept_id = 'FOODS_3'"
    ).fetchone()[0]
    print(f"\nFOODS_3 item-store series in scope: {n_foods3:,}")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED — send me the output above")
sys.exit(0 if all_ok else 1)
