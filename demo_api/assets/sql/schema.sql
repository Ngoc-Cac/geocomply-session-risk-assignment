CREATE TABLE session_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id text NOT NULL UNIQUE,
    account_id text NOT NULL,
    received_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    risk_probability double precision,
    verdict text NOT NULL,
    model_version text NOT NULL,
    payload jsonb NOT NULL
);

CREATE TABLE session_events_unscored (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id text NOT NULL UNIQUE,
    account_id text NOT NULL,
    received_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    error text NOT NULL,
    model_version text NOT NULL,
    payload jsonb NOT NULL
);
