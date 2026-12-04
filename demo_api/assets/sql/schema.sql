CREATE TABLE session_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id text NOT NULL UNIQUE,
    account_id text NOT NULL,
    received_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    payload jsonb NOT NULL
);
