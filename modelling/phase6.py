"""Phase 6: from forecasts to orders to dollars.

Run from the repo root:
  python -m modelling.phase6            validation folds only (safe to re-run)
  python -m modelling.phase6 --final    ALSO scores the holdout weeks (2015-11-09 to 2015-12-06), ONCE

Outputs (docs/results/, committed):
  phase6_policies.csv       cost, fill rate, waste per ordering policy (validation)
  phase6_tradeoff.csv       service level vs cost curve (for the Phase 7 app)
  phase6_sensitivity.csv    savings under different cost assumptions
  phase6_holdout.csv        one-time holdout result (only with --final)
"""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from modelling.config import BACKTEST_DIR, HOLDOUT_WEEKS, QUANTILES, RESULTS_DIR
from modelling.data import load_weekly_demand
from modelling.decision import (BASE_COSTS, CostAssumptions, best_multiplier, evaluate_orders,
                                quantile_at, to_order)
from modelling.metrics import qcol

KEYS = ["series_id", "decision_week_start"]
PROPOSED = "LightGBM quantile @ critical ratio"
CURRENT = "Current rule: order last week's sales"


# ------------------------------------------------------------------ helpers
def attach_prices(preds: pd.DataFrame) -> pd.DataFrame:
    info = load_weekly_demand()[KEYS + ["store_id", "avg_sell_price"]]
    out = preds.merge(info, on=KEYS, how="left", validate="many_to_one")
    assert out["avg_sell_price"].notna().all(), "missing prices for scored weeks"
    return out


def by_model(preds: pd.DataFrame) -> dict[str, pd.DataFrame]:
    frames = {m: d.set_index(KEYS).sort_index() for m, d in preds.groupby("model")}
    index = next(iter(frames.values())).index
    for m, d in frames.items():
        assert d.index.equals(index), f"{m} scored different rows"
    return frames


def policy_orders(m: dict[str, pd.DataFrame], costs: CostAssumptions, naive_k: float) -> dict[str, np.ndarray]:
    cr = costs.critical_ratio
    last_week = m["naive_last_week"][qcol(0.5)].to_numpy(float)
    orders = {
        CURRENT: to_order(last_week),
        f"Current rule, best multiplier (x{naive_k:.2f})": to_order(naive_k * last_week),
        "Poisson MA4 @ critical ratio": to_order(quantile_at(m["poisson_ma4"], cr)),
        "LightGBM median (forecast only, no decision layer)": to_order(m["lgbm_quantile"][qcol(0.5)].to_numpy()),
        PROPOSED: to_order(quantile_at(m["lgbm_quantile"], cr)),
    }
    if "lgbm_tweedie_nb" in m:
        orders["LightGBM Tweedie-NB @ critical ratio"] = to_order(quantile_at(m["lgbm_tweedie_nb"], cr))
    return orders


def policy_table(m, costs, naive_k, n_stores, n_weeks) -> pd.DataFrame:
    ref = m["lgbm_quantile"]
    demand, price = ref["actual"].to_numpy(float), ref["avg_sell_price"].to_numpy(float)
    rows = {name: evaluate_orders(q, demand, price, costs) for name, q in policy_orders(m, costs, naive_k).items()}
    table = pd.DataFrame(rows).T
    base = table.loc[CURRENT, "total_cost"]
    table["saving_vs_current"] = 1 - table["total_cost"] / base
    table["saving_per_store_per_year"] = (base - table["total_cost"]) / n_stores * 52 / n_weeks
    return table


# ------------------------------------------------------------------ analyses
def tradeoff_curve(m, costs) -> pd.DataFrame:
    ref = m["lgbm_quantile"]
    demand, price = ref["actual"].to_numpy(float), ref["avg_sell_price"].to_numpy(float)
    last_week = m["naive_last_week"][qcol(0.5)].to_numpy(float)
    rows = []
    for q in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]:
        r = evaluate_orders(to_order(quantile_at(ref, q)), demand, price, costs)
        rows.append({"policy": "lightgbm_quantile", "setting": q, **r})
    for k in [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5]:
        r = evaluate_orders(to_order(k * last_week), demand, price, costs)
        rows.append({"policy": "last_week_times_k", "setting": k, **r})
    return pd.DataFrame(rows)


def sensitivity(m) -> pd.DataFrame:
    ref = m["lgbm_quantile"]
    demand, price = ref["actual"].to_numpy(float), ref["avg_sell_price"].to_numpy(float)
    last_week = m["naive_last_week"][qcol(0.5)].to_numpy(float)
    rows = []
    for salvage in [0.0, 0.3]:
        for goodwill in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]:
            c = CostAssumptions(goodwill=goodwill, salvage=salvage)
            k = best_multiplier(last_week, demand, price, c)
            cost_current = evaluate_orders(to_order(last_week), demand, price, c)["total_cost"]
            cost_best_k = evaluate_orders(to_order(k * last_week), demand, price, c)["total_cost"]
            r = evaluate_orders(to_order(quantile_at(ref, c.critical_ratio)), demand, price, c)
            rows.append({
                "salvage": salvage, "goodwill": goodwill, "critical_ratio": round(c.critical_ratio, 3),
                "lgbm_fill_rate": r["fill_rate"],
                "saving_vs_current": 1 - r["total_cost"] / cost_current,
                "best_k_for_current_rule": k,
                "saving_vs_best_tuned_current_rule": 1 - r["total_cost"] / cost_best_k,
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ holdout
def run_holdout(costs: CostAssumptions, naive_k: float, force: bool) -> None:
    out_path = RESULTS_DIR / "phase6_holdout.csv"
    if out_path.exists() and not force:
        print(f"\nHoldout already scored on {datetime.fromtimestamp(out_path.stat().st_mtime):%Y-%m-%d %H:%M}."
              " It is scored once. Showing the saved result:")
        print(pd.read_csv(out_path, index_col=0).round(3).to_string())
        return

    from modelling.backtest import run_backtest
    from modelling.baselines import NaiveLastWeek, PoissonMovingAverage
    from modelling.features import add_empirical_quantiles, add_history_features
    from modelling.folds import holdout_fold
    from modelling.lgbm_models import LGBMNegBinomial, LGBMQuantile, set_categories

    fold = holdout_fold()
    first, last = fold.test_weeks[0], fold.test_weeks[-1]
    print(f"\nSCORING THE HOLDOUT (once): {first.date()} to {(last + pd.Timedelta(days=6)).date()}.")
    print("Base case, policy and the current rule's multiplier are frozen from validation.")
    print(f"Pre-registered primary policy: {PROPOSED}. Tweedie-NB reported as secondary.")

    # Hard cut-off: every week after the holdout is removed before features are built.
    df = load_weekly_demand(last_week=last)
    df = set_categories(add_empirical_quantiles(add_history_features(df), QUANTILES, 13))
    models = [NaiveLastWeek(), PoissonMovingAverage(4), LGBMQuantile(), LGBMNegBinomial()]
    preds = attach_prices(run_backtest(df, models, folds=[fold]))
    m = by_model(preds)
    table = policy_table(m, costs, naive_k, preds["store_id"].nunique(), HOLDOUT_WEEKS)
    table.to_csv(out_path)
    show(table, f"Holdout ({HOLDOUT_WEEKS} weeks, {first.date()} to {(last + pd.Timedelta(days=6)).date()})")


def show(table: pd.DataFrame, title: str) -> None:
    cols = ["total_cost", "fill_rate", "stockout_week_share", "waste_share",
            "saving_vs_current", "saving_per_store_per_year"]
    fmt = table[cols].copy()
    for c in ["fill_rate", "stockout_week_share", "waste_share", "saving_vs_current"]:
        fmt[c] = (fmt[c] * 100).map("{:.1f}%".format)
    for c in ["total_cost", "saving_per_store_per_year"]:
        fmt[c] = fmt[c].map("${:,.0f}".format)
    pd.set_option("display.width", 160)
    print(f"\n{title}")
    print(fmt.to_string())


# ------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="also score the holdout weeks (once)")
    parser.add_argument("--force", action="store_true", help="re-score the holdout (not recommended)")
    args = parser.parse_args()

    costs = BASE_COSTS
    preds = attach_prices(pd.read_parquet(BACKTEST_DIR / "phase5_predictions.parquet"))
    m = by_model(preds)
    n_stores, n_weeks = preds["store_id"].nunique(), preds["decision_week_start"].nunique()

    print(f"Cost assumptions (per $1 of price): stockout Cu = {costs.cu:.2f}, "
          f"leftover Co = {costs.co:.2f}  ->  critical ratio = {costs.critical_ratio:.3f}")
    print(f"Scored: {len(m['lgbm_quantile']):,} item-store-weeks, {n_stores} stores, {n_weeks} weeks (6 folds)")

    ref = m["lgbm_quantile"]
    naive_k = best_multiplier(m["naive_last_week"][qcol(0.5)].to_numpy(float),
                              ref["actual"].to_numpy(float), ref["avg_sell_price"].to_numpy(float), costs)

    table = policy_table(m, costs, naive_k, n_stores, n_weeks)
    curve = tradeoff_curve(m, costs)
    sens = sensitivity(m)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(RESULTS_DIR / "phase6_policies.csv")
    curve.round(4).to_csv(RESULTS_DIR / "phase6_tradeoff.csv", index=False)
    sens.round(4).to_csv(RESULTS_DIR / "phase6_sensitivity.csv", index=False)

    show(table, "Ordering policies on validation folds (base cost assumptions)")

    print("\nTrade-off curve, LightGBM (order at quantile q):")
    lg = curve[curve["policy"] == "lightgbm_quantile"].set_index("setting")
    print(lg[["fill_rate", "stockout_week_share", "waste_share", "total_cost"]]
          .assign(total_cost=lambda d: d["total_cost"].map("${:,.0f}".format)).round(3).to_string())

    print("\nSensitivity: LightGBM saving under other cost assumptions")
    print(sens.assign(**{c: (sens[c] * 100).map("{:.1f}%".format)
                         for c in ["lgbm_fill_rate", "saving_vs_current", "saving_vs_best_tuned_current_rule"]})
          .to_string(index=False))

    if args.final:
        run_holdout(costs, naive_k, args.force)
    else:
        print("\nHoldout NOT scored. When the policy is final, run: python -m modelling.phase6 --final")


if __name__ == "__main__":
    main()
