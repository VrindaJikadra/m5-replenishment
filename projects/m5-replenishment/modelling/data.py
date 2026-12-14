"""Load the weekly modelling table from the local DuckDB warehouse.

`last_week` cuts the data off HERE, at load time. The holdout run uses it so that
nothing after the holdout period can reach any later step: nothing downstream can
leak what it never receives.
"""
import duckdb
import pandas as pd

from modelling.config import DUCKDB_PATH, MART_TABLE


def load_weekly_demand(last_week: pd.Timestamp | None = None) -> pd.DataFrame:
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

    if last_week is not None:
        df = df[df["decision_week_start"] <= last_week].reset_index(drop=True)
        assert df["decision_week_start"].max() <= last_week
    return df


def _assert_weeks_are_contiguous(df: pd.DataFrame) -> None:
    """Lag features use shift(k) = k weeks back. That is only true with no gaps."""
    gaps = df.groupby("series_id")["decision_week_start"].diff().dropna()
    bad = gaps[gaps != pd.Timedelta(days=7)]
    if len(bad):
        raise ValueError(f"{len(bad)} non-weekly gaps found; lag features would be wrong.")
