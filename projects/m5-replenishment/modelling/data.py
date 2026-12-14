"""Load the weekly modelling table from the local DuckDB warehouse.

The sealed test weeks are removed HERE, at load time, unless a caller explicitly
asks for them. Nothing downstream can leak what it never receives.
"""
import duckdb
import pandas as pd

from modelling.config import DUCKDB_PATH, MART_TABLE, SEALED_TEST_START


def load_weekly_demand(include_sealed_test: bool = False) -> pd.DataFrame:
    if not DUCKDB_PATH.exists():
        raise FileNotFoundError(f"{DUCKDB_PATH} not found. Run Phase 2 and `dbt build --target duckdb`.")
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    try:
        df = con.execute(f"""
            SELECT
                item_id,
                store_id,
                state_id,
                CAST(decision_week_start AS DATE) AS decision_week_start,
                CAST(units_week     AS INTEGER)   AS units_week,
                CAST(days_listed    AS INTEGER)   AS days_listed,
                CAST(avg_sell_price AS DOUBLE)    AS avg_sell_price,
                CAST(snap_days      AS INTEGER)   AS snap_days,
                CAST(event_days     AS INTEGER)   AS event_days
            FROM {MART_TABLE}
        """).df()
    finally:
        con.close()

    df["decision_week_start"] = pd.to_datetime(df["decision_week_start"])
    df["series_id"] = df["item_id"] + "_" + df["store_id"]
    df = df.sort_values(["series_id", "decision_week_start"]).reset_index(drop=True)
    _assert_weeks_are_contiguous(df)

    if not include_sealed_test:
        df = df[df["decision_week_start"] < SEALED_TEST_START].reset_index(drop=True)
        assert df["decision_week_start"].max() < SEALED_TEST_START
    return df


def _assert_weeks_are_contiguous(df: pd.DataFrame) -> None:
    """Lag features use shift(k) = k weeks back. That is only true with no gaps."""
    gaps = df.groupby("series_id")["decision_week_start"].diff().dropna()
    bad = gaps[gaps != pd.Timedelta(days=7)]
    if len(bad):
        raise ValueError(f"{len(bad)} non-weekly gaps found; lag features would be wrong.")
