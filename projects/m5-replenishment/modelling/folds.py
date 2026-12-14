"""Walk-forward folds (charter decision 5).

Each fold = 4 consecutive decision weeks. A model is trained once per fold on every
week BEFORE the fold (expanding window), like a monthly retrain. Within the fold it
forecasts one week ahead each Sunday, using sales observed up to that Sunday, which
is exactly what the store would know when placing the order.
"""
from dataclasses import dataclass

import pandas as pd

from modelling.config import HOLDOUT_START, HOLDOUT_WEEKS, N_FOLDS, VALIDATION_END, WEEKS_PER_FOLD


@dataclass(frozen=True)
class Fold:
    number: int
    test_weeks: tuple

    @property
    def first_test_week(self) -> pd.Timestamp:
        return self.test_weeks[0]

    @property
    def last_train_week(self) -> pd.Timestamp:
        return self.first_test_week - pd.Timedelta(weeks=1)


def make_folds() -> list[Fold]:
    first = VALIDATION_END - pd.Timedelta(weeks=N_FOLDS * WEEKS_PER_FOLD)
    folds = []
    for i in range(N_FOLDS):
        start = first + pd.Timedelta(weeks=i * WEEKS_PER_FOLD)
        weeks = tuple(start + pd.Timedelta(weeks=k) for k in range(WEEKS_PER_FOLD))
        folds.append(Fold(number=i + 1, test_weeks=weeks))
    assert folds[-1].test_weeks[-1] < VALIDATION_END
    return folds


def holdout_fold() -> Fold:
    """The one-time holdout: 4 weeks ending the day before fold 1 starts."""
    weeks = tuple(HOLDOUT_START + pd.Timedelta(weeks=k) for k in range(HOLDOUT_WEEKS))
    assert weeks[-1] < make_folds()[0].first_test_week, "holdout must precede validation"
    return Fold(number=0, test_weeks=weeks)


def split(df: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    week = df["decision_week_start"]
    train = df[week < fold.first_test_week]
    test = df[week.isin(fold.test_weeks)]
    if test.empty:
        raise ValueError(
            f"Fold {fold.number}: no rows for test weeks "
            f"{[w.date().isoformat() for w in fold.test_weeks]}. "
            f"Latest week in the data is {week.max()} (dtype {week.dtype})."
        )
    assert train["decision_week_start"].max() < test["decision_week_start"].min(), "train overlaps test"
    return train, test


def describe_folds(folds: list[Fold]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "fold": f.number,
            "train_up_to": f.last_train_week.date(),
            "test_from": f.first_test_week.date(),
            "test_to": (f.test_weeks[-1] + pd.Timedelta(days=6)).date(),
        }
        for f in folds
    ])
