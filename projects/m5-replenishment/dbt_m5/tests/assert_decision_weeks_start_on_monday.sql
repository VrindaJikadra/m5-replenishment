-- Charter decision 2: ordering weeks run Monday-Sunday.
-- Snowflake's date_trunc('week') depends on the WEEK_START session setting, so we
-- check every decision_week_start is a whole number of weeks after a known Monday
-- (2011-01-31). Returns offending dates (a passing test returns zero rows).
select distinct decision_week_start
from {{ ref('dim_date') }}
where mod(
    {{ dbt.datediff("cast('2011-01-31' as date)", 'decision_week_start', 'day') }},
    7
) <> 0
