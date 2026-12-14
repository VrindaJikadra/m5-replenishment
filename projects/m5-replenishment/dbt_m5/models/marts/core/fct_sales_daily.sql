-- Grain: one row per item x store x date (the central fact table).
-- sell_price is the price in force that Walmart week; null = item not listed yet.
with sales as (
    select * from {{ ref('stg_m5__sales') }}
),

calendar as (
    select date_day, day_key, wm_yr_wk from {{ ref('stg_m5__calendar') }}
),

prices as (
    select store_id, item_id, wm_yr_wk, sell_price from {{ ref('stg_m5__sell_prices') }}
)

select
    calendar.date_day,
    sales.item_id,
    sales.store_id,
    sales.day_index,
    sales.units_sold,
    prices.sell_price,
    case when prices.sell_price is not null then 1 else 0 end   as is_listed,
    sales.units_sold * prices.sell_price                        as revenue
from sales
inner join calendar
    on sales.day_key = calendar.day_key
left join prices
    on  sales.store_id    = prices.store_id
    and sales.item_id     = prices.item_id
    and calendar.wm_yr_wk = prices.wm_yr_wk
