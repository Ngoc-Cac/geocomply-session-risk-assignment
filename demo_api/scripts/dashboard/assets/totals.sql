SELECT
    count(*) AS scored,
    (SELECT count(*) FROM session_events_unscored) AS unscored,
    count(*) FILTER (WHERE verdict = 'suspicious') AS suspicious,
    count(*) FILTER (WHERE verdict = 'clear') AS clear,
    avg(risk_probability) AS avg_probability
FROM session_events;
