-- Grain: one row per store.
select distinct
    store_id,
    state_id
from {{ ref('stg_m5__sales') }}
