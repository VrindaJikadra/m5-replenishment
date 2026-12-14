-- Grain: one row per item x store x day key.
-- Renames and casts only. No filters, no joins.
select
    id                                                   as series_id,
    item_id,
    dept_id,
    cat_id,
    store_id,
    state_id,
    d                                                    as day_key,
    cast(replace(d, 'd_', '') as integer)                as day_index,
    cast(sales as integer)                               as units_sold
from {{ source('m5_raw', 'sales_long') }}
