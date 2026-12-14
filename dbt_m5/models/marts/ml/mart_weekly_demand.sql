-- Modelling table. Grain: one row per item x store x decision week (Mon-Sun),
-- for the charter's modelling department only, complete weeks only.
--
-- units_week is the TARGET. Every other column describes the target week itself
-- and is known when the order is placed (charter decision 4): planned prices,
-- the calendar, events and SNAP days. Lagged sales features are NOT built here;
-- they are built per fold in Python so each backtest only sees its own past.
with daily as (
    select
        f.item_id,
        f.store_id,
        s.state_id,
        d.decision_week_start,
        f.units_sold,
        f.sell_price,
        f.is_listed,
        d.is_event_day,
        case s.state_id
            when 'CA' then d.snap_ca
            when 'TX' then d.snap_tx
            when 'WI' then d.snap_wi
        end as is_snap_day
    from {{ ref('fct_sales_daily') }} as f
    inner join {{ ref('dim_item') }}  as i on f.item_id   = i.item_id
    inner join {{ ref('dim_store') }} as s on f.store_id  = s.store_id
    inner join {{ ref('dim_date') }}  as d on f.date_day  = d.date_day
    where i.dept_id = '{{ var("modelling_dept_id") }}'
)

select
    item_id,
    store_id,
    state_id,
    decision_week_start,
    cast({{ dbt.dateadd('day', 6, 'decision_week_start') }} as date) as decision_week_end,
    sum(units_sold)       as units_week,
    count(*)              as days_observed,
    sum(is_listed)        as days_listed,
    avg(sell_price)       as avg_sell_price,
    sum(is_snap_day)      as snap_days,
    sum(is_event_day)     as event_days
from daily
group by item_id, store_id, state_id, decision_week_start
having count(*) = 7
