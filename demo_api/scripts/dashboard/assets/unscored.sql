SELECT id, received_at, session_id, account_id,
       NULL::double precision AS probability, 'invalid'::text AS verdict
FROM session_events_unscored
WHERE coalesce(%(verdict)s::text, 'invalid') = 'invalid'
