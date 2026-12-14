"""Phase 7: export a small, aggregated table that powers the Streamlit app.

Run from the repo root:   python -m modelling.export_app_data
Output: docs/app_data/policy_curves.csv  (a few thousand rows, committed)

Why this design
  Every cost metric is linear in two sums, so the app can recompute total cost for
  ANY cost assumption without row-level data:
      total_cost = leftover_value * (1 - margin) * (1 - salvage)
                 + short_value    * (margin + goodwill)
  where leftover_value = sum(leftover units x price), short_value = sum(short units x price).
  The export holds those sums per store, per policy, per setting (quantile q, or
  multiplier k for the current rule). It contains no item-level sales or forecasts,
  so the public demo needs neither the raw Kaggle files nor Snowflake.
"""
import numpy as np
import pandas as pd

from modelling.config import BACKTEST_DIR, ROOT
from modelling.decision import quantile_at, to_order
from modelling.metrics import qcol
from modelling.phase6 import attach_prices

OUT_DIR = ROOT / "docs" / "app_data"
Q_GRID = np.round(np.arange(0.05, 0.991, 0.01), 2)
K_GRID = np.round(np.arange(0.2, 3.01, 0.05), 2)


def _sums(order: np.ndarray, demand: np.ndarray, price: np.ndarray) -> dict:
    leftover = np.maximum(order - demand, 0)
    short = np.maximum(demand - order, 0)
    return {
        "item_weeks": len(demand),
        "demand_units": demand.sum(),
        "ordered_units": order.sum(),
        "sold_units": np.minimum(order, demand).sum(),
        "leftover_units": leftover.sum(),
        "short_units": short.sum(),
        "stockout_weeks": int((short > 0).sum()),
        "leftover_value": (leftover * price).sum(),
        "short_value": (short * price).sum(),
        "ordered_value": (order * price).sum(),
    }


def main() -> None:
    preds = attach_prices(pd.read_parquet(BACKTEST_DIR / "phase5_predictions.parquet"))
    n_weeks = preds["decision_week_start"].nunique()
    rows = []
    for store, part in [("All stores", preds)] + list(preds.groupby("store_id")):
        m = {name: d.sort_values(["series_id", "decision_week_start"]) for name, d in part.groupby("model")}
        ref = m["lgbm_quantile"]
        demand, price = ref["actual"].to_numpy(float), ref["avg_sell_price"].to_numpy(float)
        last_week = m["naive_last_week"][qcol(0.5)].to_numpy(float)

        for q in Q_GRID:
            for model, label in [("lgbm_quantile", "LightGBM quantile"), ("lgbm_tweedie_nb", "LightGBM Tweedie-NB")]:
                order = to_order(quantile_at(m[model], q))
                rows.append({"store": store, "policy": label, "setting": q, **_sums(order, demand, price)})
        for k in K_GRID:
            rows.append({"store": store, "policy": "Current rule (k x last week)", "setting": k,
                         **_sums(to_order(k * last_week), demand, price)})

    out = pd.DataFrame(rows)
    out["weeks_evaluated"] = n_weeks
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_DIR / "policy_curves.csv", index=False, float_format="%.4f")
    print(f"Wrote {len(out):,} rows for {out['store'].nunique()} store views to {OUT_DIR / 'policy_curves.csv'}")


if __name__ == "__main__":
    main()
