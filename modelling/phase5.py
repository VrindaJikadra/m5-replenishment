"""Phase 5: LightGBM vs baselines on the same walk-forward folds.

Run from the repo root:   python -m modelling.phase5
Runtime: roughly 10-25 minutes on a laptop (60 LightGBM fits).
Outputs:
  data/backtests/phase5_predictions.parquet   every prediction (gitignored, used in Phase 6)
  docs/results/phase5_comparison.csv          overall scores (committed)
  docs/results/phase5_by_fold.csv             scaled pinball per fold (committed)
  docs/results/phase5_feature_importance.csv  median-model importance (committed)
"""
import time

import pandas as pd

from modelling.backtest import run_backtest
from modelling.baselines import all_baselines
from modelling.config import BACKTEST_DIR, QUANTILES, RESULTS_DIR
from modelling.data import load_weekly_demand
from modelling.features import add_empirical_quantiles, add_history_features
from modelling.lgbm_models import LGBMNegBinomial, LGBMQuantile, set_categories
from modelling.metrics import summarise


class Timed:
    """Wraps a model to print how long each fold's fit takes."""

    def __init__(self, model):
        self.model, self.name, self.fold = model, model.name, 0

    def fit(self, train):
        self.fold += 1
        t = time.time()
        self.model.fit(train)
        extra = f", dispersion alpha={self.model.alpha_:.3f}" if hasattr(self.model, "alpha_") else ""
        print(f"  {self.name:<16} fold {self.fold}: fitted in {time.time() - t:,.0f}s{extra}")
        return self

    def predict(self, rows, quantiles):
        return self.model.predict(rows, quantiles)


def main() -> None:
    t0 = time.time()
    df = load_weekly_demand()
    df = add_history_features(df)
    df = add_empirical_quantiles(df, QUANTILES, window=13)
    df = set_categories(df)
    print(f"{len(df):,} rows, {df['series_id'].nunique():,} series. Training ...")

    lgbm_q, lgbm_nb = LGBMQuantile(), LGBMNegBinomial()
    importances = []

    class CaptureImportance(Timed):
        def fit(self, train):
            super().fit(train)
            importances.append(self.model.median_importance())
            return self

    models = all_baselines() + [CaptureImportance(lgbm_q), Timed(lgbm_nb)]
    preds = run_backtest(df, models)

    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(BACKTEST_DIR / "phase5_predictions.parquet", index=False)

    overall = summarise(preds, QUANTILES, ["model"]).sort_values("scaled_pinball")
    by_fold = summarise(preds, QUANTILES, ["model", "fold"])["scaled_pinball"].unstack("fold")
    by_fold = by_fold.loc[overall.index]
    imp = pd.concat(importances, axis=1).mean(axis=1)
    imp = (imp / imp.sum()).sort_values(ascending=False).rename("share_of_gain")

    overall.round(4).to_csv(RESULTS_DIR / "phase5_comparison.csv")
    by_fold.round(4).to_csv(RESULTS_DIR / "phase5_by_fold.csv")
    imp.round(4).to_csv(RESULTS_DIR / "phase5_feature_importance.csv")

    best_baseline = overall.drop(index=["lgbm_quantile", "lgbm_tweedie_nb"])["scaled_pinball"].min()
    pd.set_option("display.width", 140)
    print("\nOverall (lower pinball = better; coverage_80 should be near 0.80):")
    print(overall[["rows", "scaled_pinball", "mae_median", "bias_median",
                   "coverage_80", "coverage_90"]].round(3).to_string())
    print("\nImprovement vs best baseline (scaled pinball):")
    for m in ["lgbm_quantile", "lgbm_tweedie_nb"]:
        print(f"  {m:<16} {1 - overall.loc[m, 'scaled_pinball'] / best_baseline:+.1%}")
    print("\nScaled pinball by fold:")
    print(by_fold.round(3).to_string())
    print("\nTop 10 features (median quantile model, share of gain):")
    print(imp.head(10).round(3).to_string())
    print(f"\nDone in {(time.time() - t0) / 60:,.1f} min")


if __name__ == "__main__":
    main()
