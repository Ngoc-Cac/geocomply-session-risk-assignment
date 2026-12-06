WITH filters AS (
    SELECT %(verdict)s::text AS verdict,
           %(operator)s::text AS operator,
           %(probability)s::double precision AS probability
)
SELECT event.id, event.received_at, event.session_id, event.account_id,
       event.risk_probability AS probability, event.verdict
FROM session_events AS event
CROSS JOIN filters
WHERE (filters.verdict IS NULL OR event.verdict = filters.verdict)
  AND CASE filters.operator
      WHEN '=' THEN event.risk_probability = filters.probability
      WHEN '<=' THEN event.risk_probability <= filters.probability
      WHEN '>=' THEN event.risk_probability >= filters.probability
      WHEN '<' THEN event.risk_probability < filters.probability
      WHEN '>' THEN event.risk_probability > filters.probability
      WHEN '<>' THEN event.risk_probability <> filters.probability
      ELSE filters.operator IS NULL
  END
