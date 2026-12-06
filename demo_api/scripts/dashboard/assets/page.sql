WITH filtered AS (
    {filtered}
), matching AS (
    SELECT *
    FROM filtered
    WHERE %(through_id)s::bigint IS NULL OR id <= %(through_id)s::bigint
), bounds AS (
    SELECT count(*) AS matching_count,
           max(id) AS high_water_id,
           least(%(offset)s::bigint, greatest(count(*) - %(limit)s::bigint, 0)) AS page_offset
    FROM matching
)
SELECT bounds.*, page.*
FROM bounds
LEFT JOIN LATERAL (
    SELECT *
    FROM matching
    ORDER BY received_at DESC, id DESC
    LIMIT %(limit)s OFFSET bounds.page_offset
) AS page ON true
ORDER BY page.received_at DESC, page.id DESC;
