SELECT id, session_id, account_id, received_at
FROM session_events
WHERE id > %s
ORDER BY id
LIMIT 100;
