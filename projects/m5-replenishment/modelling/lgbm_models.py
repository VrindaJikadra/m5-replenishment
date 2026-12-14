"""Phase 5: global LightGBM forecasters (one model for all 8,230 series).

Two ways to get a range forecast, compared head to head in the backtest:

  LGBMQuantile        Direct quantile regression: one model per anchor quantile
                      (pinball-loss objective), interpolated to the full grid.

  LGBMNegBinomial     One Tweedie model for the expected demand, then a negative
                      binomial spread around it. The spread (dispersion) is fitted
                      on an INNER validation window: the last weeks of the training
                      data, predicted by a model that never saw them. Fitting it on
                      training predictions would make the ranges too narrow.

Both train on the most recent TRAIN_WINDOW_WEEKS before each fold, only on weeks
where the item was on sale all 7 days, with a fixed number of trees (no early
stopping on test data, which would leak).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import nbinom

from modelling.config import MIN_HISTORY_WEEKS
from modelling.features import evaluation_mask

TRAIN_WINDOW_WEEKS = 104      # last 2 years before each fold
INNER_VALID_WEEKS = 8         # for the negative binomial dispersion
ANCHOR_QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)

NUMERIC_FEATURES = [
    "lag_1", "lag_2", "lag_3", "lag_4", "lag_52",
    "roll_mean_4", "roll_mean_8", "roll_mean_13", "roll_mean_26",
    "roll_std_13", "zero_share_13", "history_weeks",
    "avg_sell_price", "price_ratio_13", "snap_days", "event_days", "week_of_year",
]
CATEGORICAL_FEATURES = ["item_id", "store_id", "state_id"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

BASE_PARAMS = dict(
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    seed=42,
    deterministic=True,
    force_row_wise=True,
    verbosity=-1,
)


def set_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Fix category codes once on the full panel. Uses only the list of names, no target info."""
    df = df.copy()
    for c in CATEGORICAL_FEATURES:
        df[c] = pd.Categorical(df[c], categories=sorted(df[c].unique()))
    return df


def training_rows(train: pd.DataFrame, window_weeks: int = TRAIN_WINDOW_WEEKS) -> pd.DataFrame:
    last = train["decision_week_start"].max()
    recent = train["decision_week_start"] > last - pd.Timedelta(weeks=window_weeks)
    return train[recent & evaluation_mask(train, MIN_HISTORY_WEEKS)]


def _fit(rows: pd.DataFrame, params: dict, rounds: int) -> lgb.Booster:
    data = lgb.Dataset(rows[FEATURES], label=rows["units_week"],
                       categorical_feature=CATEGORICAL_FEATURES, free_raw_data=True)
    return lgb.train(params, data, num_boost_round=rounds)


def interpolate_quantiles(anchor_preds: np.ndarray, anchors, targets) -> np.ndarray:
    """Linear interpolation from anchor quantiles to the full grid, row by row."""
    anchors = np.asarray(anchors)
    out = np.empty((anchor_preds.shape[0], len(targets)))
    for j, q in enumerate(targets):
        hi = int(np.clip(np.searchsorted(anchors, q), 1, len(anchors) - 1))
        lo = hi - 1
        w = (q - anchors[lo]) / (anchors[hi] - anchors[lo])
        out[:, j] = anchor_preds[:, lo] + w * (anchor_preds[:, hi] - anchor_preds[:, lo])
    return out


def nb_quantiles(mu: np.ndarray, alpha: float, quantiles) -> np.ndarray:
    """Negative binomial with mean mu and variance mu + alpha * mu^2."""
    mu = np.maximum(mu, 1e-6)
    n = 1.0 / alpha
    p = n / (n + mu)
    return np.column_stack([nbinom.ppf(q, n, p) for q in quantiles])


def fit_dispersion(y: np.ndarray, mu: np.ndarray) -> float:
    """Method of moments: E[(y - mu)^2 - mu] = alpha * E[mu^2]."""
    alpha = np.mean((y - mu) ** 2 - mu) / np.mean(mu ** 2)
    return float(max(alpha, 1e-4))


class LGBMQuantile:
    name = "lgbm_quantile"

    def __init__(self, rounds: int = 300):
        self.rounds = rounds
        self.models: dict[float, lgb.Booster] = {}

    def fit(self, train: pd.DataFrame):
        rows = training_rows(train)
        self.models = {
            q: _fit(rows, {**BASE_PARAMS, "objective": "quantile", "alpha": q}, self.rounds)
            for q in ANCHOR_QUANTILES
        }
        return self

    def predict(self, rows: pd.DataFrame, quantiles) -> np.ndarray:
        anchor = np.column_stack([self.models[q].predict(rows[FEATURES]) for q in ANCHOR_QUANTILES])
        anchor = np.sort(np.maximum(anchor, 0), axis=1)   # no negatives, no quantile crossing
        return interpolate_quantiles(anchor, ANCHOR_QUANTILES, quantiles)

    def median_importance(self) -> pd.Series:
        b = self.models[0.5]
        return pd.Series(b.feature_importance("gain"), index=b.feature_name())


class LGBMNegBinomial:
    name = "lgbm_tweedie_nb"

    def __init__(self, rounds: int = 400):
        self.rounds = rounds
        self.params = {**BASE_PARAMS, "objective": "tweedie", "tweedie_variance_power": 1.2}
        self.alpha_: float | None = None
        self.model: lgb.Booster | None = None

    def fit(self, train: pd.DataFrame):
        # 1. Dispersion from an inner validation window the inner model never saw
        cutoff = train["decision_week_start"].max() - pd.Timedelta(weeks=INNER_VALID_WEEKS)
        inner_train = train[train["decision_week_start"] <= cutoff]
        inner_valid = train[train["decision_week_start"] > cutoff]
        inner_valid = inner_valid[evaluation_mask(inner_valid, MIN_HISTORY_WEEKS)]
        inner_model = _fit(training_rows(inner_train), self.params, self.rounds)
        mu_valid = inner_model.predict(inner_valid[FEATURES])
        self.alpha_ = fit_dispersion(inner_valid["units_week"].to_numpy(float), mu_valid)

        # 2. Final mean model on all training weeks
        self.model = _fit(training_rows(train), self.params, self.rounds)
        return self

    def predict(self, rows: pd.DataFrame, quantiles) -> np.ndarray:
        mu = self.model.predict(rows[FEATURES])
        return nb_quantiles(mu, self.alpha_, quantiles)
