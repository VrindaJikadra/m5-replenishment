-- Every item-store series must have exactly one row per day of sales history.
-- Returns offending series (a passing test returns zero rows).
select
    item_id,
    store_id,
    count(*) as days_present
from {{ ref('fct_sales_daily') }}
group by item_id, store_id
having count(*) <> {{ var('expected_days_per_series') }}
