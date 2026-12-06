SELECT id, session_id, account_id, received_at, NULL::double precision AS risk_probability, 'invalid'::text AS verdict, model_version, error
FROM session_events_unscored
WHERE session_id = %s;
