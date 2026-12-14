# Project Charter — M5 Grocery Replenishment

**Status:** Locked 14 Dec 2026. Changes require a dated entry in the change log below.

## Business question
Each week, how many units of each perishable food item should each store order to minimise the combined cost of stockouts and waste?

## Decisions

| # | Decision | Locked choice |
|---|---|---|
| 1 | Scope | All of M5 loaded to Snowflake; modelling on `FOODS_3` across all 10 stores (~8,230 item-store series) |
| 2 | Decision cadence | Weekly periodic review. Order at Sunday close, delivered Monday, covers Mon–Sun. Target = 7-day demand total per item-store. Perishable: unsold stock written off, no carry-over (single-period newsvendor) |
| 3 | Costs | Unit cost = 70% of sell price (30% gross margin). Cu = lost margin + goodwill penalty. Co = unit cost − salvage (salvage = 0). Order quantity = forecast quantile at critical ratio Cu / (Cu + Co). Sensitivity-tested in Phase 6 |
| 4 | Information available at decision time | ALLOWED: sales up to and including order day; calendar, events, SNAP days; retailer's planned sell prices. FORBIDDEN: any statistic computed using data after the order day (scaling, target encoding, global means) |
| 5 | Validation | Rolling-origin walk-forward: 6 folds × 4 weekly decisions, ending 2016-05-22. ~~Final 4 weeks (to 2016-06-19) = sealed test~~ Holdout = 2015-11-09 to 2015-12-06, scored once (see change log) |
| 6 | Success metrics | Forecast: pinball loss, prediction-interval coverage. Business: expected total cost (overage + underage) and fill rate vs "order last week's sales" baseline |

## Assumptions to state in the final write-up
- M5 is US Walmart data used as an open benchmark; framed as an Australian grocer engagement.
- Observed sales are used as a proxy for demand (censored by stockouts). Acknowledge as a limitation.
- Cost percentages are assumptions, not Walmart figures.

## Change log
| Date | Change | Reason |
|---|---|---|
| 2026-12-14 | Charter locked | — |
| 2026-12-14 | Evaluation set = item-store-weeks listed all 7 days with at least 4 prior fully listed weeks | Can't order an unlisted item; a forecast needs some history. Same rule for every model |
| 2026-12-14 | Models are retrained once per fold (every 4 weeks) and forecast 1 week ahead each Sunday using sales up to that Sunday | Mirrors a monthly retrain and weekly ordering |
| 2026-12-14 | LightGBM trains on the most recent 104 weeks before each fold, fixed tree count, no early stopping | Runtime on a laptop; recent behaviour is most relevant; early stopping on test weeks would leak |
| 2026-12-14 | Base-case goodwill penalty = 50% of price (critical ratio 0.533), stress-tested from 0% to 400% and with 30% salvage | Charter defined Cu = margin + goodwill but gave no goodwill value. MUST be confirmed before the sealed test is scored |
| 2026-12-14 | Base case CONFIRMED before sealed test: goodwill 50%, salvage 0 (critical ratio 0.533). Primary policy pre-registered: LightGBM quantile @ critical ratio; Tweedie-NB secondary | Conservative, charter-consistent headline; higher-goodwill and salvage scenarios reported as sensitivity |
| 2026-12-14 | CORRECTION: sales data ends 2016-05-22 (d_1941), not 2016-06-19. The planned sealed test (2016-05-23 to 2016-06-19) has no sales data: those were Kaggle's hidden scoring days. Discovered when the first `--final` run found no rows; nothing was scored. | Planning error in Phase 1 (calendar end date mistaken for sales end date) |
| 2026-12-14 | New holdout = 2015-11-09 to 2015-12-06, the 4 weeks just before validation fold 1. No model had been scored on these weeks when the base case and primary policy were frozen. Data after 2015-12-06 is removed before the holdout run. | The most recent 4 weeks were validation fold 6 and had already been viewed, so they could not serve as a blind test. Trade-off: the holdout is earlier than the validation period, not later |
