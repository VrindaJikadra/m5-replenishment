# M5 Grocery Replenishment: Probabilistic Forecasting + Newsvendor Ordering

> Work in progress. Final README (results, architecture diagram, live demo link) written in Phase 7.

**Business question:** How many units of each perishable item should each store order each week to minimise stockout + waste cost?

**Stack:** Snowflake · dbt Core · Python (LightGBM, statsforecast) · Streamlit · DuckDB/Parquet (post-trial demo)

See [`docs/charter.md`](docs/charter.md) for scope, assumptions, and validation design.

## Repo layout
```
data/        raw Kaggle files + parquet (gitignored)
ingest/      download checks and load scripts
dbt_m5/      dbt project: staging -> star schema, with tests
modelling/   walk-forward backtests, models, decision layer
app/         Streamlit app
sql/         one-off Snowflake admin scripts
docs/        charter, model card, decisions log
```
