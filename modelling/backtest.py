"""Walk-forward backtest harness.

Run from the repo root:   python -m modelling.backtest
Outputs:
  data/backtests/phase4_predictions.parquet   every prediction (gitignored)
  docs/results/phase4_baselines.csv           summary table (committed)
"""
import time

import numpy as np
import pandas as pd

from modelling.baselines import all_baselines
from modelling.config import BACKTEST_DIR, MIN_HISTORY_WEEKS, QUANTILES, RESULTS_DIR
from modelling.data import load_weekly_demand
from modelling.features import add_empirical_quantiles, add_history_features, evaluation_mask
from modelling.folds import describe_folds, make_folds, split
from modelling.metrics import qcol, summarise


def run_backtest(df: pd.DataFrame, models, quantiles=QUANTILES, folds=None) -> pd.DataFrame:
    folds = make_folds() if folds is None else folds
    out = []
    for fold in folds:
        train, test = split(df, fold)
        test = test[evaluation_mask(test, MIN_HISTORY_WEEKS)]
        for model in models:
            model.fit(train)
            pred = model.predict(test, quantiles)
            assert pred.shape == (len(test), len(quantiles)), f"{model.name}: wrong output shape"
            assert not np.isnan(pred).any(), f"{model.name}: NaN predictions"
            frame = pd.DataFrame(pred, columns=[qcol(q) for q in quantiles], index=test.index)
            frame.insert(0, "model", model.name)
            frame.insert(1, "fold", fold.number)
            frame.insert(2, "series_id", test["series_id"])
            frame.insert(3, "decision_week_start", test["decision_week_start"])
            frame.insert(4, "actual", test["units_week"])
            out.append(frame)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    t0 = time.time()
    print("Loading weekly demand (sealed test weeks excluded) ...")
    df = load_weekly_demand()
    print(f"  {len(df):,} rows, {df['series_id'].nunique():,} series, "
          f"{df['decision_week_start'].min().date()} to {df['decision_week_start'].max().date()}")

    print("Building history features ...")
    df = add_history_features(df)
    df = add_empirical_quantiles(df, QUANTILES, window=13)

    print("\nWalk-forward folds:")
    print(describe_folds(make_folds()).to_string(index=False))

    print("\nRunning baselines ...")
    preds = run_backtest(df, all_baselines())

    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(BACKTEST_DIR / "phase4_predictions.parquet", index=False)

    overall = summarise(preds, QUANTILES, ["model"]).sort_values("scaled_pinball")
    by_fold = summarise(preds, QUANTILES, ["model", "fold"])["scaled_pinball"].unstack("fold")
    overall.round(4).to_csv(RESULTS_DIR / "phase4_baselines.csv")

    pd.set_option("display.width", 140)
    print("\nOverall (lower pinball = better; coverage_80 should be near 0.80):")
    print(overall[["rows", "scaled_pinball", "mae_median", "bias_median",
                   "coverage_80", "coverage_90"]].round(3).to_string())
    print("\nScaled pinball by fold:")
    print(by_fold.round(3).to_string())
    print(f"\nDone in {time.time() - t0:,.0f}s")


if __name__ == "__main__":
    main()
