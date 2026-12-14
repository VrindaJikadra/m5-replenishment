{{ config(severity = 'warn') }}
-- Data-quality expectation, not a hard rule: units should only sell while an item
-- has a price. Any rows returned are logged as a WARNING for investigation.
select
    item_id,
    store_id,
    date_day,
    units_sold
from {{ ref('fct_sales_daily') }}
where is_listed = 0
  and units_sold > 0
