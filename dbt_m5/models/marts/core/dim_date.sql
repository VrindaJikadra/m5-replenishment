-- Grain: one row per calendar date (includes 28 future days with no sales).
-- decision_week_start = Monday of the Mon-Sun ordering week (charter decision 2).
with cal as (
    select * from {{ ref('stg_m5__calendar') }}
),

walmart_weeks as (
    select wm_yr_wk, min(date_day) as walmart_week_start_date
    from cal
    group by wm_yr_wk
)

select
    cal.date_day,
    cal.day_key,
    cal.day_index,
    cal.wm_yr_wk,
    ww.walmart_week_start_date,
    cast({{ dbt.date_trunc('week', 'cal.date_day') }} as date)          as decision_week_start,
    cal.weekday_name,
    cal.month_number,
    cal.year_number,
    cal.event_name_1,
    cal.event_type_1,
    cal.event_name_2,
    cal.event_type_2,
    case when cal.event_name_1 is not null or cal.event_name_2 is not null
         then 1 else 0 end                                               as is_event_day,
    cal.snap_ca,
    cal.snap_tx,
    cal.snap_wi,
    case when cal.day_index <= {{ var('expected_days_per_series') }}
         then 1 else 0 end                                               as has_sales_history
from cal
inner join walmart_weeks as ww
    on cal.wm_yr_wk = ww.wm_yr_wk
