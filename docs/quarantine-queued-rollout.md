# Deferred whole-file scan candidate — not production activation

This draft integrates a bounded alternate mode into the existing RQ upload
helper. In ordinary operation every switch remains off, the existing worker
functions, file storage, upload limits, authorization and job-status contracts
remain unchanged. The scanner's HTTP endpoint retains its 32 MiB limit.

| Existing queued flow | Full plan limit | Candidate switch |
|---|---:|---|
| Photo | 200 MiB | VERIFYD_QUEUE_QUARANTINE_PHOTO |
| Audio | 500 MiB | VERIFYD_QUEUE_QUARANTINE_AUDIO |
| Document | 250 MiB | VERIFYD_QUEUE_QUARANTINE_DOCUMENT |
| Trust Mail | 250 MiB | VERIFYD_QUEUE_QUARANTINE_TRUST_MAIL |

The producer performs the existing route entitlement and size checks, submits
an owner-only private snapshot to the dedicated signed mailbox, and queues the
same RQ job ID with a signed binding to the job, owner, filename, flow and mail
suppression setting. A worker uses the short-lived, exact-object read credential described in
quarantine-delegated-credentials-rollout.md, verifies that signed binding against its current job, waits for
a fresh authenticated result and rechecks the full digest before using the
existing storage helper. The original processor owns its established result,
billing and storage behavior. Blocked/missing/invalid results never reach the
application processor. No new public endpoint, frontend changes, database
migration, new service, or provider token is introduced by this branch.

The dormant private scanner option uses the same sandbox and signature freshness
policy with whole-file limits up to 500 MiB. It does not split objects into
unverified chunks or weaken archive/encrypted-container limits. It is not
enabled on any live service.

Before activation:
- Validate the current worker names/immutable IDs on Render, current worker
  queue routing and private scratch disk capacity (up to two copies while
  verifying; 1 GiB plus processing artifacts at the ceiling).
- Use only the tested per-job delegation mode, with public verification keys.
  Never copy regular app bucket, producer or scanner credentials to workers.
  Verify exact-object access denial and public proof end to end.
- Capacity test the exact deployed image with whole legitimate files at each
  existing plan maximum, archives, signature updates, concurrent small and large
  requests, backpressure and timed-out/canceled jobs. A single serial scanner
  must not starve already-live profile, email, voicemail or school uploads.
- Exercise RQ backlog, delayed/expired descriptors, worker crash/restart,
  duplicate job replay, exactly-once billing/certification, authorization
  revocation, feedback through actual web/native clients, and fallback under
  scanner or storage failure. The queue wrapper deliberately fails closed;
  it must not be treated as a completed production retry/idempotency design.
- Do not set VERIFYD_QUEUE_QUARANTINE_* until those tests pass. Do not combine
  them with synchronous VERIFYD_UPLOAD_SCAN_* on the same large routes.

VIDEO, WIDGET_VIDEO and DOCS_BULK currently accept up to 2 GiB, beyond the
validated candidate. They require a separately proven large-file policy and
capacity before enforcement. The synchronous VERIFY_SEAL endpoint has a 150 MiB
limit, so needs a dedicated nonblocking verification path or validated
response-time budget. No blanket 32/500 MiB cap may replace existing limits.

External Resend and Hostinger attachments require a separate durable deferred
delivery design: verify the provider message and recipient authorization first,
record an owner-bound pending attachment and recoverable provider reference;
preserve text delivery; obtain bytes outside open database transactions; scan
before complex content validation or private publication; recheck recipient
access and provider-event idempotency before attaching the bytes. The Hostinger
cron is a distinct producer identity and requires separate quarantine-only
credentials. Existing legacy downloads, provider recordings, linked media and
alternate storage remain unverified; do not claim retrospective protection or
scan/delete customer data as part of synthetic testing.
