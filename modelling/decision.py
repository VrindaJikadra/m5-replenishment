"""Phase 6: turn range forecasts into order quantities and dollars (the newsvendor).

All costs are per unit, as a fraction of that week's sell price p (charter decision 3):
    unit cost c        = (1 - margin) * p              (margin 30% -> c = 0.7p)
    underage  Cu       = margin * p + goodwill * p     (a lost sale: lost profit + annoyed customer)
    overage   Co       = c - salvage * c               (an unsold unit: written off; salvage 0 for perishables)
    critical ratio     = Cu / (Cu + Co)

Newsvendor rule: order the critical-ratio quantile of the demand forecast.

Limitation stated in the write-up: observed sales are used as demand. When a store
ran out, true demand was higher than recorded sales (censored demand), so lost
sales are, if anything, understated for every policy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from modelling.config import QUANTILES
from modelling.metrics import qcol


@dataclass(frozen=True)
class CostAssumptions:
    margin: float = 0.30     # charter: 30% gross margin
    goodwill: float = 0.50   # ASSUMPTION (charter change log): stockout penalty = 50% of price
    salvage: float = 0.00    # charter: perishables written off

    @property
    def cu(self) -> float:          # per $1 of price
        return self.margin + self.goodwill

    @property
    def co(self) -> float:          # per $1 of price
        return (1 - self.margin) * (1 - self.salvage)

    @property
    def critical_ratio(self) -> float:
        return self.cu / (self.cu + self.co)


BASE_COSTS = CostAssumptions()


def quantile_at(preds: pd.DataFrame, q: float, grid=QUANTILES) -> np.ndarray:
    """Forecast at any quantile level q, interpolated from the 21-point grid."""
    grid = np.asarray(grid)
    q = float(np.clip(q, grid[0], grid[-1]))
    hi = int(np.clip(np.searchsorted(grid, q), 1, len(grid) - 1))
    lo = hi - 1
    w = (q - grid[lo]) / (grid[hi] - grid[lo])
    a = preds[qcol(grid[lo])].to_numpy(float)
    b = preds[qcol(grid[hi])].to_numpy(float)
    return a + w * (b - a)


def to_order(x: np.ndarray) -> np.ndarray:
    """Whole units, never negative. Round UP: the smallest order meeting the quantile."""
    return np.ceil(np.maximum(x, 0) - 1e-9)


def evaluate_orders(order: np.ndarray, demand: np.ndarray, price: np.ndarray,
                    costs: CostAssumptions = BASE_COSTS) -> pd.Series:
    sold = np.minimum(order, demand)
    leftover = np.maximum(order - demand, 0)
    short = np.maximum(demand - order, 0)
    waste_cost = (leftover * price * costs.co).sum()
    stockout_cost = (short * price * costs.cu).sum()
    return pd.Series({
        "total_cost": waste_cost + stockout_cost,
        "waste_cost": waste_cost,
        "stockout_cost": stockout_cost,
        "fill_rate": sold.sum() / demand.sum(),               # share of demand served
        "stockout_week_share": (short > 0).mean(),            # share of item-weeks that ran out
        "waste_share": leftover.sum() / max(order.sum(), 1),  # share of ordered units unsold
        "units_ordered": order.sum(),
        "purchase_value": (order * price * (1 - costs.margin)).sum(),
    })


def best_multiplier(last_week: np.ndarray, demand: np.ndarray, price: np.ndarray,
                    costs: CostAssumptions, grid=np.round(np.arange(0.2, 3.01, 0.05), 2)) -> float:
    """Give the client's rule its best shot: order k x last week, k chosen to minimise cost."""
    totals = [evaluate_orders(to_order(k * last_week), demand, price, costs)["total_cost"] for k in grid]
    return float(grid[int(np.argmin(totals))])
