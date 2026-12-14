-- Type-2 style price history. Grain: one row per store x item x price period.
-- A new period starts when the price changes OR a week is missing (gaps-and-islands).
with prices as (
    select * from {{ ref('int_prices_weekly') }}
),

flagged as (
    select
        *,
        case
            when lag(sell_price) over (partition by store_id, item_id order by week_seq) = sell_price
             and lag(week_seq)   over (partition by store_id, item_id order by week_seq) = week_seq - 1
            then 0
            else 1
        end as is_new_period
    from prices
),

numbered as (
    select
        *,
        sum(is_new_period) over (
            partition by store_id, item_id
            order by week_seq
            rows between unbounded preceding and current row
        ) as period_number
    from flagged
),

periods as (
    select
        store_id,
        item_id,
        period_number,
        sell_price,
        min(week_start_date) as valid_from_date,
        max(week_end_date)   as valid_to_date,
        min(wm_yr_wk)        as first_wm_yr_wk,
        max(wm_yr_wk)        as last_wm_yr_wk,
        count(*)             as weeks_in_period
    from numbered
    group by store_id, item_id, period_number, sell_price
)

select
    {{ dbt_utils.generate_surrogate_key(['store_id', 'item_id', 'period_number']) }} as price_period_key,
    store_id,
    item_id,
    period_number,
    sell_price,
    lag(sell_price) over (partition by store_id, item_id order by period_number)    as previous_sell_price,
    valid_from_date,
    valid_to_date,
    first_wm_yr_wk,
    last_wm_yr_wk,
    weeks_in_period,
    case when last_wm_yr_wk = max(last_wm_yr_wk) over () then 1 else 0 end         as is_current
from periods
