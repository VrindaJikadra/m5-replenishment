"""Baseline forecasters. Every later model must beat these to earn its complexity.

All share one interface so the backtest harness treats them like any ML model:
    fit(train_df)  -> self
    predict(rows)  -> array of shape (n_rows, n_quantiles), sorted along axis 1
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson


class NaiveLastWeek:
    """The client's current policy: order what sold last week. Same value at every quantile."""
    name = "naive_last_week"

    def fit(self, train: pd.DataFrame):
        return self

    def predict(self, rows: pd.DataFrame, quantiles) -> np.ndarray:
        return np.repeat(rows[["lag_1"]].to_numpy(dtype=float), len(quantiles), axis=1)


class PoissonMovingAverage:
    """Recent average as the expected demand, Poisson spread around it."""

    def __init__(self, window: int = 4):
        self.window = window
        self.name = f"poisson_ma{window}"

    def fit(self, train: pd.DataFrame):
        return self

    def predict(self, rows: pd.DataFrame, quantiles) -> np.ndarray:
        mu = rows[f"roll_mean_{self.window}"].to_numpy(dtype=float)
        return np.column_stack([poisson.ppf(q, mu) for q in quantiles])


class EmpiricalQuantile:
    """Quantiles of the series' own last `window` weeks. No distribution assumed."""

    def __init__(self, window: int = 13):
        self.window = window
        self.name = f"empirical_q{window}"

    def fit(self, train: pd.DataFrame):
        return self

    def predict(self, rows: pd.DataFrame, quantiles) -> np.ndarray:
        cols = [f"emp{self.window}_q{q}" for q in quantiles]
        return np.sort(rows[cols].to_numpy(dtype=float), axis=1)


def all_baselines():
    return [NaiveLastWeek(), PoissonMovingAverage(4), EmpiricalQuantile(13)]
