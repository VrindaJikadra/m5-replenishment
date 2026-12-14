-- A store-item can only have one price on any given date.
-- Returns pairs of overlapping price periods (a passing test returns zero rows).
select
    a.store_id,
    a.item_id,
    a.period_number as period_a,
    b.period_number as period_b
from {{ ref('dim_item_store_price_history') }} as a
inner join {{ ref('dim_item_store_price_history') }} as b
    on  a.store_id = b.store_id
    and a.item_id  = b.item_id
    and a.period_number < b.period_number
    and a.valid_from_date <= b.valid_to_date
    and b.valid_from_date <= a.valid_to_date
