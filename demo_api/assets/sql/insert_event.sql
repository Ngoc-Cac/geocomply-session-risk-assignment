INSERT INTO session_events (session_id, account_id, payload)
VALUES (%s, %s, %s)
ON CONFLICT (session_id) DO NOTHING
RETURNING id, session_id, account_id, received_at;
