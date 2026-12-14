-- =====================================================================
-- Phase 2: RAW landing tables. Run automatically by ingest/02_load_snowflake.py
-- (you can also run it by hand in Snowsight as M5_DEVELOPER).
-- RAW mirrors the source exactly, plus two audit columns on every row.
-- =====================================================================
USE ROLE M5_DEVELOPER;
USE WAREHOUSE WH_M5_XS;
USE SCHEMA M5.RAW;

CREATE TABLE IF NOT EXISTS raw.sales_long (
    id            VARCHAR       COMMENT 'Source series id: <item>_<store>_evaluation',
    item_id       VARCHAR,
    dept_id       VARCHAR,
    cat_id        VARCHAR,
    store_id      VARCHAR,
    state_id      VARCHAR,
    d             VARCHAR       COMMENT 'Day key d_1..d_1941, joins to calendar.d',
    sales         NUMBER(10,0)  COMMENT 'Units sold that day',
    _source_file  VARCHAR       COMMENT 'Stage file this row came from',
    _loaded_at    TIMESTAMP_LTZ COMMENT 'When this row was loaded'
) COMMENT = 'M5 daily unit sales, unpivoted from wide CSV. No other transformation.';

CREATE TABLE IF NOT EXISTS raw.calendar (
    date          DATE,
    wm_yr_wk      NUMBER(10,0),
    weekday       VARCHAR,
    wday          NUMBER(2,0),
    month         NUMBER(2,0),
    year          NUMBER(4,0),
    d             VARCHAR,
    event_name_1  VARCHAR,
    event_type_1  VARCHAR,
    event_name_2  VARCHAR,
    event_type_2  VARCHAR,
    snap_ca       NUMBER(1,0),
    snap_tx       NUMBER(1,0),
    snap_wi       NUMBER(1,0),
    _source_file  VARCHAR,
    _loaded_at    TIMESTAMP_LTZ
) COMMENT = 'M5 calendar: dates, Walmart weeks, events, SNAP days.';

CREATE TABLE IF NOT EXISTS raw.sell_prices (
    store_id      VARCHAR,
    item_id       VARCHAR,
    wm_yr_wk      NUMBER(10,0),
    sell_price    FLOAT,
    _source_file  VARCHAR,
    _loaded_at    TIMESTAMP_LTZ
) COMMENT = 'M5 weekly sell price per item-store.';

CREATE TABLE IF NOT EXISTS raw.load_audit (
    run_id             VARCHAR,
    table_name         VARCHAR,
    files_loaded       NUMBER,
    rows_expected      NUMBER,
    rows_loaded        NUMBER,
    checksum_expected  NUMBER,
    checksum_loaded    NUMBER,
    status             VARCHAR,
    loaded_at          TIMESTAMP_LTZ DEFAULT CURRENT_TIMESTAMP()
) COMMENT = 'One row per table per load run: source-vs-target reconciliation.';
