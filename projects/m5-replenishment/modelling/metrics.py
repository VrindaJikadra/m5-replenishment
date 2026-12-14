"""Forecast-quality metrics for quantile forecasts (charter decision 6)."""
import numpy as np
import pandas as pd


def qcol(q: float) -> str:
    return f"q{q}"


def pinball_loss(y: np.ndarray, pred: np.ndarray, q: float) -> np.ndarray:
    """Penalises under-forecasts by q and over-forecasts by (1 - q)."""
    diff = y - pred
    return np.maximum(q * diff, (q - 1) * diff)


def score(preds: pd.DataFrame, quantiles) -> pd.Series:
    y = preds["actual"].to_numpy(dtype=float)
    losses = np.column_stack([pinball_loss(y, preds[qcol(q)].to_numpy(), q) for q in quantiles])
    median = preds[qcol(0.5)].to_numpy()
    return pd.Series({
        "rows": len(preds),
        "mean_weekly_units": y.mean(),
        "pinball": losses.mean(),
        # pinball relative to average demand: comparable across folds and series
        "scaled_pinball": losses.mean() / y.mean(),
        "mae_median": np.abs(y - median).mean(),
        "bias_median": (median - y).mean(),  # >0 = forecasts too high
        "coverage_80": ((y >= preds[qcol(0.1)]) & (y <= preds[qcol(0.9)])).mean(),
        "coverage_90": ((y >= preds[qcol(0.05)]) & (y <= preds[qcol(0.95)])).mean(),
    })


def summarise(preds: pd.DataFrame, quantiles, by: list[str]) -> pd.DataFrame:
    return preds.groupby(by, sort=False).apply(lambda d: score(d, quantiles), include_groups=False)
