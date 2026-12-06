INSERT INTO session_events (session_id, account_id, risk_probability, verdict, model_version, payload)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (session_id) DO NOTHING
RETURNING id, session_id, account_id, received_at, risk_probability, verdict, model_version, NULL::text AS error;
