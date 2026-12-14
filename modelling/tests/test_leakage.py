"""Leakage tests: the evidence behind 'zero data leakage' on your resume.

Run from the repo root:  python -m pytest modelling/tests -q
These use a small synthetic panel, so they run in seconds and need no real data.
"""
import numpy as np
import pandas as pd
import pytest

from modelling.config import HOLDOUT_WEEKS, N_FOLDS, QUANTILES, VALIDATION_END, WEEKS_PER_FOLD
from modelling.features import add_empirical_quantiles, add_history_features
from modelling.folds import holdout_fold, make_folds, split


@pytest.fixture
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    weeks = pd.date_range("2014-01-06", "2016-05-16", freq="7D")  # Mondays
    rows = []
    for s in range(5):
        for w in weeks:
            rows.append({
                "series_id": f"S{s}", "decision_week_start": w,
                "units_week": int(rng.poisson(10)), "days_listed": 7,
                "avg_sell_price": 2.0 + 0.1 * rng.integers(0, 3),
            })
    return pd.DataFrame(rows)


FEATURE_PREFIXES = ("lag_", "roll_", "zero_share", "history_weeks", "price_ratio", "emp13_")


def _features(df):
    out = add_empirical_quantiles(add_history_features(df), QUANTILES, window=13)
    cols = [c for c in out.columns if c.startswith(FEATURE_PREFIXES)]
    return out.set_index(["series_id", "decision_week_start"])[cols].sort_index()


def test_changing_future_sales_does_not_change_past_features(panel):
    cutoff = pd.Timestamp("2015-06-01")
    before = _features(panel)

    # Charter decision 4: at the Sunday before `cutoff`, the store does NOT know sales for
    # the cutoff week or later, but DOES know its own planned price for the cutoff week.
    tampered = panel.copy()
    week_col = tampered["decision_week_start"]
    tampered.loc[week_col >= cutoff, "units_week"] = 999_999   # unknown: sales from cutoff on
    tampered.loc[week_col > cutoff, "avg_sell_price"] = 123.0  # unknown: prices after cutoff
    after = _features(tampered)

    week = before.index.get_level_values("decision_week_start")
    known_at_cutoff = week <= cutoff  # features FOR the cutoff week may use only earlier weeks
    pd.testing.assert_frame_equal(before[known_at_cutoff], after[known_at_cutoff])


def test_folds_are_ordered_non_overlapping_and_end_with_the_data():
    folds = make_folds()
    assert len(folds) == N_FOLDS
    all_weeks = [w for f in folds for w in f.test_weeks]
    assert len(all_weeks) == len(set(all_weeks)) == N_FOLDS * WEEKS_PER_FOLD
    assert all(w.dayofweek == 0 for w in all_weeks), "decision weeks must start on Monday"
    assert max(all_weeks) < VALIDATION_END
    assert all_weeks == sorted(all_weeks)


def test_split_never_trains_on_test_weeks(panel):
    for fold in make_folds():
        train, test = split(panel, fold)
        assert train["decision_week_start"].max() < test["decision_week_start"].min()
        assert set(test["decision_week_start"]) <= set(fold.test_weeks)


def test_holdout_is_unscored_window_just_before_validation():
    hold = holdout_fold()
    folds = make_folds()
    fold_weeks = {w for f in folds for w in f.test_weeks}
    assert len(hold.test_weeks) == HOLDOUT_WEEKS
    assert not set(hold.test_weeks) & fold_weeks, "holdout overlaps a validation fold"
    assert hold.test_weeks[-1] + pd.Timedelta(weeks=1) == folds[0].first_test_week
    assert all(w.dayofweek == 0 for w in hold.test_weeks)
