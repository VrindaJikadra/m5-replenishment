-- Grain: one row per item (product), with its department and category.
select distinct
    item_id,
    dept_id,
    cat_id
from {{ ref('stg_m5__sales') }}
