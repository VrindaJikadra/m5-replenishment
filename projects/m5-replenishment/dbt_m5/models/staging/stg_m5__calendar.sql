-- Grain: one row per calendar date.
-- "DATE" is quoted because DATE is also a type name; works on Snowflake and DuckDB.
select
    cast("DATE" as date)                                 as date_day,
    d                                                    as day_key,
    cast(replace(d, 'd_', '') as integer)                as day_index,
    cast(wm_yr_wk as integer)                            as wm_yr_wk,
    weekday                                              as weekday_name,
    cast(wday as integer)                                as walmart_weekday_number,
    cast(month as integer)                               as month_number,
    cast(year as integer)                                as year_number,
    event_name_1,
    event_type_1,
    event_name_2,
    event_type_2,
    cast(snap_ca as integer)                             as snap_ca,
    cast(snap_tx as integer)                             as snap_tx,
    cast(snap_wi as integer)                             as snap_wi
from {{ source('m5_raw', 'calendar') }}
