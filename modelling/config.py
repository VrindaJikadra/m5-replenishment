"""Single source of truth for the modelling phases. Mirrors docs/charter.md."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DUCKDB_PATH = ROOT / "data" / "m5.duckdb"
MART_TABLE = "dev_marts.mart_weekly_demand"   # built by `dbt build --target duckdb`
BACKTEST_DIR = ROOT / "data" / "backtests"     # predictions (gitignored)
RESULTS_DIR = ROOT / "docs" / "results"        # small summary tables (committed)

# Charter decision 5: walk-forward validation
# Sales history ends Sunday 2016-05-22 (d_1941). The calendar runs 28 days further,
# but those were Kaggle's hidden scoring days: no sales data exists for them.
VALIDATION_END = pd.Timestamp("2016-05-23")    # first Monday with NO data; folds end before it

# Holdout (charter change log 2026-12-14): the 4 weeks just BEFORE the validation folds.
# Never scored before the base case and primary policy were frozen. Scored once.
HOLDOUT_START = pd.Timestamp("2015-11-09")     # Monday; holdout runs to Sunday 2015-12-06
HOLDOUT_WEEKS = 4
N_FOLDS = 6
WEEKS_PER_FOLD = 4

# Quantiles every model must predict. The Phase 6 newsvendor policy orders at
# the quantile closest to the critical ratio, so the grid needs good coverage.
QUANTILES = tuple(np.round(np.arange(0.05, 0.951, 0.05), 3)) + (0.975, 0.99)

# Which item-store-weeks we score (charter change log, 2026-12-14):
#   - the item was on sale all 7 days (you can't order an unlisted item), and
#   - at least MIN_HISTORY_WEEKS fully listed weeks before it (enough history to forecast).
MIN_HISTORY_WEEKS = 4
