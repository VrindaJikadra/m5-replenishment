-- Grain: one row per store x item x Walmart week, with the week's date range
-- and a gap-free week sequence number (used to detect missing weeks).
with weeks as (
    select
        wm_yr_wk,
        min(date_day) as week_start_date,
        max(date_day) as week_end_date
    from {{ ref('stg_m5__calendar') }}
    group by wm_yr_wk
),

weeks_sequenced as (
    select
        *,
        row_number() over (order by wm_yr_wk) as week_seq
    from weeks
)

select
    p.store_id,
    p.item_id,
    p.wm_yr_wk,
    w.week_seq,
    w.week_start_date,
    w.week_end_date,
    p.sell_price
from {{ ref('stg_m5__sell_prices') }} as p
inner join weeks_sequenced as w
    on p.wm_yr_wk = w.wm_yr_wk
