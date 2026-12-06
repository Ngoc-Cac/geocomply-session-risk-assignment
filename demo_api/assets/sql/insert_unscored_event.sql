INSERT INTO session_events_unscored (session_id, account_id, error, model_version, payload)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (session_id) DO NOTHING
RETURNING id, session_id, account_id, received_at, NULL::double precision AS risk_probability, 'invalid'::text AS verdict, model_version, error;
