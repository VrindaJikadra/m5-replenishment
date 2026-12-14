-- Grain: one row per store x item x Walmart week.
select
    store_id,
    item_id,
    cast(wm_yr_wk as integer)                            as wm_yr_wk,
    cast(sell_price as {{ dbt.type_numeric() }})         as sell_price
from {{ source('m5_raw', 'sell_prices') }}
