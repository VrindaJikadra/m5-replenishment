"""Checks on the newsvendor maths."""
import numpy as np
import pandas as pd

from modelling.config import QUANTILES
from modelling.decision import CostAssumptions, evaluate_orders, quantile_at, to_order
from modelling.metrics import qcol


def test_critical_ratio_matches_charter_formula():
    c = CostAssumptions(margin=0.3, goodwill=0.0, salvage=0.0)
    assert np.isclose(c.critical_ratio, 0.3)            # pure margin: 0.3 / (0.3 + 0.7)
    c = CostAssumptions(margin=0.3, goodwill=0.5, salvage=0.0)
    assert np.isclose(c.critical_ratio, 0.8 / 1.5)


def test_costs_on_a_hand_worked_example():
    # Price $2, Cu = 0.8 x 2 = $1.60 per short unit, Co = 0.7 x 2 = $1.40 per leftover unit
    c = CostAssumptions(margin=0.3, goodwill=0.5, salvage=0.0)
    r = evaluate_orders(order=np.array([10.0, 5.0]), demand=np.array([7.0, 8.0]),
                        price=np.array([2.0, 2.0]), costs=c)
    assert np.isclose(r["waste_cost"], 3 * 1.4)          # 3 left over in week 1
    assert np.isclose(r["stockout_cost"], 3 * 1.6)       # 3 short in week 2
    assert np.isclose(r["fill_rate"], (7 + 5) / 15)


def test_ordering_the_critical_ratio_quantile_minimises_expected_cost():
    rng = np.random.default_rng(3)
    demand = rng.negative_binomial(2, 2 / (2 + 12), size=200_000).astype(float)
    c = CostAssumptions(margin=0.3, goodwill=0.5)
    price = np.ones_like(demand)
    costs = {q: evaluate_orders(np.full_like(demand, q), demand, price, c)["total_cost"] for q in range(0, 40)}
    best_q = min(costs, key=costs.get)
    assert best_q == np.quantile(demand, c.critical_ratio, method="inverted_cdf")


def test_quantile_at_interpolates_between_grid_points():
    row = pd.DataFrame({qcol(q): [q * 100] for q in QUANTILES})
    assert np.isclose(quantile_at(row, 0.53)[0], 53.0)
    assert to_order(np.array([-1.0, 0.0, 2.0, 2.01]))[0] == 0
    assert list(to_order(np.array([2.0, 2.01]))) == [2, 3]
