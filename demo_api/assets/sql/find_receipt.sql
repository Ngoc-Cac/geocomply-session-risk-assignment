SELECT id, session_id, account_id, received_at
FROM session_events
WHERE session_id = %s;
