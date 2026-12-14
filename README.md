# Grocery Replenishment Optimiser

**Probabilistic demand forecasting + newsvendor ordering for 8,230 grocery item-store series.**
Snowflake · dbt · DuckDB · Python · LightGBM · Streamlit

> **Live demo:** [Streamlit Community Cloud link](https://m5-replenishment-druagjo5646n2hwdrtetfj.streamlit.app/)

![App screenshot](docs/img/app.png)

## The business problem

Every week a grocery store must decide how many units of each perishable item to order.
Order too few and shelves go empty (lost sales, unhappy customers). Order too many and stock is
thrown away. The incumbent rule in this case study is the common heuristic **"order what sold last week."**

This project answers: *how much should each store order, and what is it worth?*

## Results at a glance

| | Current rule | This project | Change |
|---|---|---|---|
| Stockout + waste cost (validation, 24 weeks) | $1,973,627 | $1,708,944 | **−13.4%** |
| Same, on a one-time holdout (4 unseen weeks) | $305,155 | $261,247 | **−14.4%** |
| Fill rate (share of demand served), validation | 82.1% | 84.7% | +2.6 pts |
| Item-weeks with a stockout, validation | 40.8% | 34.3% | −6.5 pts |
| Share of ordered stock wasted, validation | 17.1% | 15.2% | −1.9 pts |
| Saving per store per year (annualised) | | **≈ $57k** | |

- **Better on all three operational measures at once:** availability up, stockouts down, waste down.
- **Re-tuning the incumbent rule doesn't close the gap:** its best multiplier (0.95 × last week) saves only 0.5%.
- **Forecast accuracy:** the global LightGBM quantile model cuts pinball loss **20%** vs the best statistical
  baseline and **39%** vs the incumbent rule, with **calibrated** 80% intervals (79.7% coverage).

"Cost" includes a goodwill penalty for stockouts, so it is an economic cost, not accounting profit (see *Assumptions*).

## Architecture

```mermaid
flowchart LR
    A[Kaggle M5 CSVs] --> B[DuckDB: unpivot wide to long, export Parquet]
    B --> C[(Snowflake RAW<br/>load + reconciliation audit)]
    B --> E[(DuckDB local warehouse)]
    C --> D[dbt: staging, star schema,<br/>weekly modelling mart]
    E --> D
    D --> F[Python walk-forward backtest<br/>baselines + LightGBM]
    F --> G[Newsvendor decision layer<br/>orders + dollars]
    G --> H[Aggregated app data]
    H --> I[Streamlit app]
```

The same dbt project builds on **Snowflake** (`--target dev`) and on a **local DuckDB** file (`--target duckdb`),
so the pipeline and the demo keep working after the Snowflake trial ends.

![dbt lineage](docs/img/lineage.png)

## How it works

**1. Ingestion with reconciliation.** The 1,947-column sales file is unpivoted to 59M rows (one per item-store-day),
loaded to Snowflake from Parquet, and reconciled against the source on row counts and a total-units checksum.
Every load is logged in `RAW.LOAD_AUDIT`. Snowflake runs on one X-Small warehouse with 60-second auto-suspend and
resource monitors.

**2. dbt star schema.** Staging views only rename and cast. Marts hold the logic: `fct_sales_daily`
(grain: item × store × day), `dim_item`, `dim_store`, `dim_date`, and a type-2 price history built with a
gaps-and-islands pattern. **53 data tests and 1 unit test**, including: fact row count equals source, every series
has 1,941 days, price periods never overlap, and decision weeks always start on Monday.

**3. Forecasting.** One **global** LightGBM model across all series, trained per quantile (pinball loss),
forecasting next week's demand as a *range* (21 quantiles). Features use only information available when the order
is placed: lagged and rolling sales, planned price vs recent price, SNAP and event days, and item and store identifiers.

**4. Decision.** The newsvendor rule orders the **critical-ratio quantile** of the forecast:

```
critical ratio = Cu / (Cu + Co)
Cu (one unit short)     = margin + goodwill    = 0.30 + 0.50 = 0.80 per $1 of price
Co (one unit left over) = cost x (1 - salvage) = 0.70 x 1.00 = 0.70 per $1 of price
critical ratio          = 0.80 / 1.50          = 0.533
```

A unit test confirms on simulated demand that ordering this quantile minimises expected cost.

## Validation: how the numbers were protected

- **Walk-forward backtest:** 6 folds × 4 weekly decisions (Dec 2015 to May 2016). Each fold trains only on earlier
  weeks and forecasts one week ahead, exactly as the store would each Sunday.
- **Leakage tests:** a pytest overwrites all future sales with 999,999 and asserts that no past feature changes.
  The test was checked against a deliberately planted leak, which it caught.
- **Pre-registration:** the cost base case and the primary model were frozen and committed to git *before*
  the holdout was scored.
- **One-time holdout:** 9 Nov to 6 Dec 2015 (includes Thanksgiving), scored once. The script refuses to re-score it.

**A correction worth noting.** The original plan reserved the final 4 calendar weeks (to 19 June 2016) as the
holdout. When it was run, no data came back: the M5 sales history ends on 22 May 2016, and the last 28 calendar
days were Kaggle's hidden scoring period. The most recent 4 weeks with data had already been viewed as validation
fold 6, so they could not serve as a blind test. Instead, the 4 weeks just *before* validation were used: they had
never been scored when the decisions were frozen. The trade-off is that the holdout is earlier than the validation
period, not later. Both decisions are dated in [`docs/charter.md`](docs/charter.md).

## Detailed results

**Forecast accuracy** (6 folds, 197,438 item-store-weeks; scaled pinball = loss ÷ average weekly demand)

| Model | Scaled pinball ↓ | 80% coverage (target 0.80) | 90% coverage (target 0.90) |
|---|---|---|---|
| **LightGBM quantile** | **0.106** | **0.797** | **0.903** |
| LightGBM Tweedie + negative binomial | 0.110 | 0.837 | 0.904 |
| Poisson, 4-week moving average | 0.132 | 0.679 | 0.761 |
| Empirical quantiles, last 13 weeks | 0.143 | 0.699 | 0.793 |
| Order last week's sales | 0.174 | 0.190 | 0.190 |

**Ordering policies** (base-case costs)

| Policy | Validation saving | Holdout saving |
|---|---|---|
| Current rule, best multiplier | 0.5% | 0.6% |
| Poisson MA4 at critical ratio | 4.9% | 4.5% |
| **LightGBM quantile at critical ratio (primary, pre-registered)** | **13.4%** | **14.4%** |
| LightGBM Tweedie-NB at critical ratio (secondary) | 14.8% | 18.3% |

**Sensitivity.** The saving against the *best-tuned* incumbent rule grows as stockouts get more expensive:
from 13% at the base case to **27%** when a lost sale costs 4× price, and **32%** with 30% salvage value.
A multiplier on last week's sales cannot express "be 90% sure"; a quantile forecast can.

## Findings worth discussing

- **The forecast drives the saving at near-symmetric costs.** With a critical ratio of 0.533 (next to the median),
  ordering the median costs about the same as ordering at the critical ratio. The decision layer then buys
  availability rather than dollars. Its dollar value appears when stockouts cost more (see *Sensitivity*).
- **The best forecaster on average isn't always the cheapest to order with.** Tweedie-NB had slightly worse
  pinball loss but lower ordering cost twice, because the order uses one quantile while pinball averages over all of
  them. It is reported as secondary because it wasn't the pre-registered model, and it's the first candidate for the
  next iteration.
- **Recent demand dominates** feature importance (4-week mean, last week, 8-week mean ≈ 81% of gain). The gain over
  baselines comes from weighting history optimally across thousands of series and from calibrated uncertainty, not
  from calendar effects.

## Assumptions and limitations

- **Costs are assumptions:** 30% margin, 50% goodwill, 0% salvage. Explore others with the app's sliders.
- **Sales stand in for demand.** Weeks that sold out under-record true demand (censoring), for every policy.
- **Single-period newsvendor:** no carry-over stock, lead times, case-pack sizes or shelf-capacity limits.
- **US Walmart (M5) data** used as an open benchmark and framed as an Australian grocer engagement.

## Run it yourself

```bash
conda env create -f environment.yml && conda activate m5
# 1. Put calendar.csv, sell_prices.csv, sales_train_evaluation.csv (Kaggle M5) in data/raw/
python ingest/00_check_raw.py
python ingest/01_build_local_duckdb.py            # local warehouse + Parquet
python ingest/02_load_snowflake.py                # optional: Snowflake (needs ~/.dbt/profiles.yml)
cd dbt_m5 && dbt deps && dbt build --target duckdb && cd ..
python -m pytest modelling/tests -q               # leakage and maths tests
python -m modelling.backtest                      # Phase 4 baselines
python -m modelling.phase5                        # LightGBM (~10 min)
python -m modelling.phase6                        # ordering policies and sensitivity
python -m modelling.export_app_data               # small aggregated file for the app
streamlit run app/app.py
```

## Repository layout

```
ingest/      load checks, DuckDB landing, Snowflake load + reconciliation
sql/         Snowflake setup (cost guardrails, roles) and RAW tables
dbt_m5/      dbt project: staging, star schema, tests, unit test
modelling/   features, folds, baselines, LightGBM, newsvendor, tests
app/         Streamlit app (reads docs/app_data and docs/results only)
docs/        charter + decision log, results tables, images
```

## Data

[M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart), used under the
competition's terms. Raw data is not redistributed. This repository contains only code and aggregated results.
