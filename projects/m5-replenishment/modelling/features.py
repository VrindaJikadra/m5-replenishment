"""History features: built ONLY from weeks strictly before the decision week.

Rule: every sales-based feature for week t is computed from units_week shifted
by at least one week. modelling/tests/test_leakage.py proves this by changing
future sales and checking that no past feature moves.
"""
import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 4, 52)
WINDOWS = (4, 8, 13, 26)


def _past(df: pd.DataFrame, col: str) -> pd.Series:
    """Column shifted one week back within each series: what we knew at order time."""
    return df.groupby("series_id", sort=False)[col].shift(1)


def _rolling(past: pd.Series, keys: pd.Series, window: int, min_periods: int = 1):
    return past.groupby(keys, sort=False).rolling(window, min_periods=min_periods)


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["series_id", "decision_week_start"]).reset_index(drop=True).copy()
    keys = df["series_id"]
    g = df.groupby("series_id", sort=False)

    for lag in LAGS:
        df[f"lag_{lag}"] = g["units_week"].shift(lag)

    past_units = _past(df, "units_week")
    for w in WINDOWS:
        df[f"roll_mean_{w}"] = _rolling(past_units, keys, w).mean().reset_index(level=0, drop=True)
    df["roll_std_13"] = _rolling(past_units, keys, 13, 2).std().reset_index(level=0, drop=True)
    df["zero_share_13"] = (
        _rolling((past_units == 0).astype(float).where(past_units.notna()), keys, 13)
        .mean().reset_index(level=0, drop=True)
    )

    # How much usable history exists before this week (fully listed weeks only)
    fully_listed = (df["days_listed"] == 7).astype(int)
    df["history_weeks"] = fully_listed.groupby(keys, sort=False).cumsum() - fully_listed

    # Price: this week's planned price vs the recent past (known at order time)
    past_price = _past(df, "avg_sell_price")
    price_ref = _rolling(past_price, keys, 13).mean().reset_index(level=0, drop=True)
    df["price_ratio_13"] = df["avg_sell_price"] / price_ref

    df["week_of_year"] = df["decision_week_start"].dt.isocalendar().week.astype(int)
    return df


def evaluation_mask(df: pd.DataFrame, min_history_weeks: int) -> pd.Series:
    return (df["days_listed"] == 7) & (df["history_weeks"] >= min_history_weeks)


def add_empirical_quantiles(df: pd.DataFrame, quantiles, window: int = 13) -> pd.DataFrame:
    """Quantiles of the last `window` weeks of sales, per series (a baseline input)."""
    keys = df["series_id"]
    past_units = _past(df, "units_week")
    for q in quantiles:
        df[f"emp{window}_q{q}"] = (
            _rolling(past_units, keys, window, 4).quantile(q).reset_index(level=0, drop=True)
        )
    return df
