SELECT id, session_id, account_id, received_at, risk_probability, verdict, model_version, NULL::text AS error
FROM session_events
WHERE session_id = %s;
