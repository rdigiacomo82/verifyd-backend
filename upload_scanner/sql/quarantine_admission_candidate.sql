-- REVIEW ONLY: apply to disposable PostgreSQL in CI, NOT production.
-- Deliberately independent of existing business tables, no destructive DDL.
CREATE TABLE verifyd_quarantine_admission_candidate (
    job_id text PRIMARY KEY CHECK (job_id ~ '^[0-9a-f]{32}$'),
    app text NOT NULL CHECK (app IN ('circle','safety','docs','handle','video','classroom','therapy')),
    owner_id text NOT NULL CHECK (length(owner_id) BETWEEN 1 AND 200),
    resource_id text NOT NULL CHECK (length(resource_id) BETWEEN 1 AND 200),
    source text NOT NULL CHECK (source IN ('direct_upload','external_resend','external_hostinger','legacy_private_object','alternate_storage','provider_recording','linked_media')),
    sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    size_bytes bigint NOT NULL CHECK (size_bytes BETWEEN 1 AND 2147483648),
    created_epoch bigint NOT NULL,
    expires_epoch bigint NOT NULL CHECK (expires_epoch = created_epoch + 3600),
    state text NOT NULL DEFAULT 'pending' CHECK (state IN ('pending','no_detection','blocked','inconclusive','consumed')),
    consumed_at timestamptz,
    CHECK ((state = 'consumed') = (consumed_at IS NOT NULL))
);
CREATE INDEX verifyd_quarantine_admission_owner_candidate
    ON verifyd_quarantine_admission_candidate (app, owner_id, resource_id);
