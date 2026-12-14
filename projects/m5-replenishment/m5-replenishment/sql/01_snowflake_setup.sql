-- =====================================================================
-- M5 Replenishment Project — Phase 1: cost-safe Snowflake setup
-- Run top-to-bottom in a Snowsight SQL worksheet, signed in as yourself.
-- Idempotent: safe to re-run.
-- =====================================================================

USE ROLE ACCOUNTADMIN;

-- ---------------------------------------------------------------------
-- 1. COST GUARDRAIL: resource monitor (hard stop before credits run out)
--    60 credits is well under the $400 trial balance on Standard edition.
--    Check your per-credit price under Admin > Cost Management and adjust.
-- ---------------------------------------------------------------------
CREATE OR REPLACE RESOURCE MONITOR rm_m5_portfolio
  WITH CREDIT_QUOTA = 60
  FREQUENCY = MONTHLY
  START_TIMESTAMP = IMMEDIATELY
  TRIGGERS
    ON 50 PERCENT DO NOTIFY
    ON 75 PERCENT DO NOTIFY
    ON 90 PERCENT DO SUSPEND             -- finish running queries, then stop
    ON 100 PERCENT DO SUSPEND_IMMEDIATE; -- kill everything

-- Stop any runaway query account-wide after 1 hour
ALTER ACCOUNT SET STATEMENT_TIMEOUT_IN_SECONDS = 3600;

-- ---------------------------------------------------------------------
-- 2. THE ONLY WAREHOUSE WE USE: X-Small, 60s auto-suspend
-- ---------------------------------------------------------------------
CREATE WAREHOUSE IF NOT EXISTS wh_m5_xs
  WAREHOUSE_SIZE = 'XSMALL'
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE
  COMMENT = 'M5 portfolio project. Do not resize above XS without a documented reason.';

ALTER WAREHOUSE wh_m5_xs SET
  RESOURCE_MONITOR = rm_m5_portfolio
  STATEMENT_TIMEOUT_IN_SECONDS = 1800;

-- The trial ships with COMPUTE_WH: put it under the same limits
ALTER WAREHOUSE IF EXISTS compute_wh SET
  WAREHOUSE_SIZE = 'XSMALL'
  AUTO_SUSPEND = 60
  RESOURCE_MONITOR = rm_m5_portfolio;

-- ---------------------------------------------------------------------
-- 3. LEAST-PRIVILEGE ROLE that owns the project database
-- ---------------------------------------------------------------------
CREATE ROLE IF NOT EXISTS m5_developer;
GRANT ROLE m5_developer TO ROLE SYSADMIN;          -- keep role hierarchy tidy
GRANT USAGE, OPERATE ON WAREHOUSE wh_m5_xs TO ROLE m5_developer;

SET my_user = CURRENT_USER();
GRANT ROLE m5_developer TO USER IDENTIFIER($my_user);

CREATE DATABASE IF NOT EXISTS m5 COMMENT = 'M5 retail replenishment portfolio project';
GRANT OWNERSHIP ON DATABASE m5 TO ROLE m5_developer COPY CURRENT GRANTS;

-- ---------------------------------------------------------------------
-- 4. SERVICE USER FOR dbt (key-pair auth, no password)
--    After generating your key (see Phase 1 instructions), run:
--    ALTER USER dbt_m5_svc SET RSA_PUBLIC_KEY = '<contents of rsa_key.pub without header/footer lines>';
-- ---------------------------------------------------------------------
CREATE USER IF NOT EXISTS dbt_m5_svc
  TYPE = SERVICE
  DEFAULT_ROLE = m5_developer
  DEFAULT_WAREHOUSE = wh_m5_xs
  DEFAULT_NAMESPACE = m5.raw
  COMMENT = 'dbt Core service user, key-pair auth only';
GRANT ROLE m5_developer TO USER dbt_m5_svc;

-- ---------------------------------------------------------------------
-- 5. RAW LANDING ZONE (as the project role, not ACCOUNTADMIN)
-- ---------------------------------------------------------------------
USE ROLE m5_developer;
USE WAREHOUSE wh_m5_xs;
USE DATABASE m5;

CREATE SCHEMA IF NOT EXISTS raw COMMENT = 'Untouched source data. Loaded once, never edited.';

CREATE FILE FORMAT IF NOT EXISTS raw.ff_parquet TYPE = PARQUET;
CREATE FILE FORMAT IF NOT EXISTS raw.ff_csv
  TYPE = CSV
  PARSE_HEADER = TRUE
  FIELD_OPTIONALLY_ENCLOSED_BY = '"';

CREATE STAGE IF NOT EXISTS raw.stg_m5
  COMMENT = 'Internal stage for M5 files (Parquet sales, CSV calendar/prices)';

-- ---------------------------------------------------------------------
-- 6. VERIFY: paste these results back to me
-- ---------------------------------------------------------------------
USE ROLE ACCOUNTADMIN;
SHOW RESOURCE MONITORS LIKE 'RM_M5_PORTFOLIO';
SHOW WAREHOUSES;          -- check: size X-Small, auto_suspend 60, resource_monitor set
SHOW SCHEMAS IN DATABASE m5;
