# Durable quarantine transport — isolated staging candidate

This branch does NOT enable production scanning, change frontends, alter existing
routes, change upload limits, or migrate the database. No real account or file
may be used in the existing synthetic-only validation bucket.

## Proposed permanent transport
1. Backend authorizes the upload/source, retains existing per-plan limits,
   snapshots exact bytes, and submits a random-ID payload to a dedicated private
   R2 bucket with conditional create. It publishes a signed, expiring job
   descriptor only after complete payload commit. No user names, paths, email
   addresses, storage credentials or provider IDs in mailbox objects.
2. Independently hosted scanner pulls jobs over authenticated S3 HTTPS from
   that dedicated bucket; no inbound public scanner port, production access
   token, database credentials, mail credentials, or other storage buckets.
3. Scanner downloads once into private bounded scratch, checks size/digest,
   scans the ENTIRE file, then conditionally creates a digest-bound signed
   verdict. The backend checks descriptor, verdict, expiry, authorization and
   exact byte hash before using a new private snapshot. Unknown, expired,
   altered, missing or blocked verdict cannot release bytes.
4. Production must separately introduce owner-bound PostgreSQL job/outbox
   records, once-only delivery/processing, crash recovery, quota/backpressure,
   result freshness and retry policy, queue polling fairness, bounded resource
   consumption, monitoring, lifecycle cleanup and retention. The test Registry
   uses SQLite; it is not a production migration or endpoint.

## Security boundary
- Only the validation bucket is hardcoded into R2ValidationStore. Use
  Object Read & Write tokens limited to that exact bucket and different
  credentials for producer and scanner. Prove other buckets denied using
  non-sensitive test objects (no customer content). Existing staging bucket's
  r2.dev/public custom domains are disabled; its lifecycle is 24 hours.
- HMAC request and result keys must be distinct, random and secret. Generate
  separately for each environment. For permanent worker consider asymmetric
  signing (producer and scanner sign with independent private keys; each
  receives only the other's verification key) and separate request/result
  buckets with read-only/write scope as appropriate.
- No public presigned quarantine URLs, previews, provider filenames, shared
  private bucket credentials, scanner-side delivery, or false "safe" labels.
  Scanner processes remain non-root with restricted subprocess network and
  file access; service-level outbound policy must be independently verified.
- No automatic deletion of production or legacy files. A positive scan result
  is a point-in-time no-detection verdict, not a safety guarantee.

## Larger uploads
Actual existing entitlements (main.py): Video 50/150/500/2048 MiB, widget video
2048 MiB, Photo 10/25/50/200 MiB, Audio 25/75/150/500 MiB, Docs/Trust Desk/
Trust Mail up to 250 MiB, seal verification up to 150 MiB. Circle external
mail caps are 8 MiB each/16 MiB total/3 files. Keep all limits unchanged.
The mailbox supports transport up to 2048 MiB; this does NOT prove scan coverage.
The existing deployed engine gate is 32 MiB. CI large engine probe tests whole
synthetic WAVs at 33/200/250/500 MiB and a stored ZIP with a harmless test
signature after a 33 MiB WAV. The 512 MiB test configuration is NOT approved
for all file types or real traffic. ClamAV has a 2 GiB internal limit and
resource constraints; exact 2 GiB entitlement and bounded archive processing
need an independently verified capacity/engine policy. Never treat separate
chunk scans as complete whole-object coverage. Maintain existing production
behavior until supported limits and latency are verified.

## Source-specific integration (not wired in this prototype)
- Resend and Hostinger inbound: persist an owner-bound deferred attachment
  record after validated provider/envelope checks, fetch bytes with existing
  allowlist and size checks OUTSIDE long-lived DB transactions, then hold
  in quarantine prior to complex content parsing. After verified verdict,
  recheck ownership and provider ID/idempotency; publish through existing
  storage path. Existing unscanned warnings remain until validated. No
  download of blocked/pending content. Do not break body delivery or retries.
- Legacy files: enumerate from authorized DB records only; copy exact object
  version to a separate quarantine job with digest and owner/action binding.
  Never bulk-delete existing files. Decide handling on mismatch or detection
  after dry-run inventory; recheck access on every request; do not reset
  previous signed evidence or claim old files already scanned.
- Alternate paths: inspect link-fetched media, provider recordings, Lens,
  widget, installer/admin paths, upload/worker queues and any presigned
  direct-to-storage writers. Preserve legitimate fetch constraints; stage
  bytes before parsing and before a public URL or job is issued. Direct
  storage uploads must target quarantine only, never served buckets.
- Therapy's structured library text is not a file upload; inspect local
  imports and shared attachment routes instead of scanning text needlessly.

The Registry tests source-scoped ownership at the protocol level only.
Provider jobs, production API endpoints, database role/membership ACLs, user
interface, authentication, and mobile-device end-to-end flows still require
real staging tests. No tests here use user data or production credentials.

## PostgreSQL admission candidate (additional isolated validation)
The additive migration `upload_scanner/sql/quarantine_admission_candidate.sql`
is for a disposable CI database first. It is not installed in production.
`upload_scanner/quarantine_admission.py` records the authenticated app,
owner, resource, source, exact digest, size and expiry. It verifies the
signed verdict and downloads a verified private snapshot before acquiring the
transactional lock; it repeats authorization and validates the locked job
before a single DB-only consume. Consume rolls back with the application
transaction on any exception. The test runs every combination of seven
app labels and seven source types, checks cross-app/owner/resource denial,
pending/blocked and revocation denial, and concurrent replay/rollback.
These are synthetic authorization tests, NOT seven working app endpoints.
The authorization callback MUST lock the existing domain ACL records in
the same PostgreSQL transaction. No live ACL implementation, submission
idempotency, durable outbox, or worker-side delivery is wired. External
network operations and file publication are not allowed inside the consume
callback. Orphan, quota, cleanup and retry policies must be implemented
and tested before production admission. The test uses only an isolated
loopback PostgreSQL fixture, not production DB settings.

Permanent storage: a new, separate production quarantine bucket may be
created empty with public access disabled; do not permit application
traffic until production mailbox transport, worker and all admission paths
are implemented, signed verdict key rotation and storage retention are
validated, and existing entitlements are preserved. Provision independent
bucket-only S3 credentials for each role. Never copy staging credentials or
existing app-wide storage tokens. The current transport remains validation-
bucket-only by design. Do not insert secrets into this repository.

## Validation polling worker candidate
The bounded `quarantine_worker_candidate.py` is a single-tick building
block for a private worker. It lists only the fixed signed-request prefix,
processes at most 16 jobs serially, checks existing results, skips malformed
IDs, advances the pagination cursor even on rejected requests, and emits
only summary counts. The R2 adapter explicitly accepts only the validation
store and validation bucket. It is not a process supervisor or a running
service; retry/backoff, freshness checks and capacity metrics still need
hosted cross-service testing. Existing production paths remain unchanged.

## Route inventory from main as of December 19, 2026
- Circle: `trust_voice_attachments.py` send, metadata and download;
  `trust_voice_circle_email.py` file upload/download; 
  `trust_voice_circle_email_transport.py` inbound attachment fetch/persist;
  `trust_voice_circle_email_apex_gateway.py` alternate inbound storage;
  `trust_voice_voicemail_greetings.py` audio; shared profile media.
- Safety: shared profile media and attachment services, school roster
  document/managed roster and incident chat paths; verify role-specific
  access separately, preserve safety communications and roster text flow.
- Docs: `main.py` document, Trust Desk ZIP/bulk, Trust Mail, seal and
  certificate verification; existing public certificate verification
  contracts must not be accidentally converted to account-only.
- Video: `main.py` video/audio/photo and widget ingress, link retrieved
  media, existing async workers and private group video recording streams.
- Classroom: `trust_voice_classroom_quarantine.py` assignment uploads and
  shared attachment components. Its health response explicitly states
  malware scanner inactive and file download unavailable. Preserve those
  protections and classroom text workflows.
- Therapy and Handle: inspected dedicated library, practice, registration,
  certificate and app modules do not show direct multipart file ingress;
  shared profile/communication attachment and alternate endpoints require
  route and role-specific review. Do not equate absence of a direct
  multipart handler with proven whole-application coverage.

A seven-app endpoint test matrix still requires two isolated test identities,
actual route-specific auth, clean fixtures, controlled scanner failure and
harmless antivirus fixture rejection. No antivirus test file is to be sent
to a live route that still bypasses the scanner. This inventory is a review
starting point, not proof that every possible alternate path is covered.

## Existing upload gate transport integration
The already-reviewed 14 opt-in upload flags in `upload_scan_gate.py` now
have a **validation-only** mailbox transport option. The original HTTPS
transport remains the default; disabled flags still perform zero transport
I/O. Set `VERIFYD_UPLOAD_SCANNER_TRANSPORT=r2_validation` and
`VERIFYD_RUN_R2_VALIDATION_TRANSPORT=1` only in the named synthetic
producer/scanner services. Every request must match an exact known benign,
EICAR or fixture archive byte sequence. Production service names and
arbitrary content are rejected. There is no production mode.

For an independently started synthetic scanner worker, run
`VERIFYD_RUN_R2_VALIDATION_WORKER=1 python -m upload_scanner.quarantine_validation_runner`
in the isolated scanner service only, after installing boto3 with compatible
conditional R2 puts and providing staging credentials and two independent
32-byte random hex signing keys via secret manager. The producer and scanner
credentials are separately scoped to the validation bucket. Both roles need
matching request/result signing keys; never reuse production or unrelated
authentication secrets. The gate polls a signed digest-bound verdict with
bounded waiting, rejects arbitrary content and times out closed. The worker
does not release data. The validation bucket's existing 24-hour lifecycle
cleans up partial/abandoned requests; no production retention changes.

Local tests exercise the real gate and worker protocol at all 14 feature
switches with a disposable store and mocked verdict engine; CI additionally
runs real ClamAV through the gate with the benign and EICAR fixtures.
This is not a live application upload or authorized production gate mode.
The existing draft route placement checks remain separate. Public certificate
verification, inbound mail imports, provider recording paths and large
entitlements need further work. Neither a 32 MiB size limit nor changes to the
existing success response may be applied to production routes globally.

For hosted one-shot verification on the scanner service only:
`VERIFYD_RUN_R2_HOSTED_GATE_PROBE=1 python -m upload_scanner.quarantine_hosted_gate_probe`.
This launches two credential-separated child processes with ephemeral signing
keys and real R2/ClamAV, checks both credentials deny all three existing app
buckets and the new production quarantine bucket, and checks three existing
gate flows using synthetic fixtures. It deletes only exact completed
synthetic keys. No persistent signing keys are created, no customer data is
read, no public gateway is used, and no production service is redeployed.
Two processes in one staging container are not independent hosted services.

## Dormant bounded production transport candidate
A separate fixed `R2ProductionStore` targets only
`verifyd-upload-quarantine-production`. It is never used by the synthetic
staging adapter. The production candidate uses the existing service identity
`verifyd-backend` for the producer and the **future** service name
`verifyd-upload-scanner-production` for the scanner. On either service,
`VERIFYD_PRODUCTION_MAILBOX_ENABLED=1` is required; absence, invalid mode, or
credentials for the opposite role fail closed. The following secrets must be
set through the authorized secret manager after scoped credential creation:
`VERIFYD_PRODUCTION_R2_ACCOUNT_ID`,
`VERIFYD_PRODUCTION_PRODUCER_ACCESS_KEY` and `VERIFYD_PRODUCTION_PRODUCER_SECRET_KEY`
**on backend only**; `VERIFYD_PRODUCTION_SCANNER_ACCESS_KEY` and
`VERIFYD_PRODUCTION_SCANNER_SECRET_KEY` **on scanner only**. Both roles need
matching, independently random 32-byte hex
`VERIFYD_PRODUCTION_MAILBOX_REQUEST_KEY_HEX` and
`VERIFYD_PRODUCTION_MAILBOX_RESULT_KEY_HEX`. Never put the actual values in
Git, chat, or logs. No credentials have been created or placed by this change.

The producer supports `VERIFYD_UPLOAD_SCANNER_TRANSPORT=r2_production` only
for the five reviewed bounded lanes with existing caps: PROFILE_MEDIA
(3 MiB), VOICEMAIL_GREETING (3 MiB), CLASSROOM_QUARANTINE (8 MiB),
SAFETY_ROSTER_DOCUMENT (3,000,000 bytes), and direct CIRCLE_EMAIL (8 MiB).
Each existing lane flag defaults OFF; all other flows are deliberately
ineligible. No smaller limits are imposed on any existing disabled lane.
This does not cover inbound email or allow Classroom attachment downloads.
The production runtime image candidate is
`upload_scanner/Dockerfile.production-worker`. It verifies the bucket scope,
current definitions and benign/test-signature readiness before polling.
It never opens an upload endpoint; optional private liveness is health-only.
The 24-hour lifecycle on the dedicated temporary mailbox-copy prefix is a
fallback for failed or abandoned jobs; the protocol job lifetime is one
hour. No canonical app storage is covered by that lifecycle.

Do not deploy or activate this candidate until the distinct scoped
credentials, real cross-service proof, per-route auth/latency testing, safe
capacity and rollback behavior have been validated. A new permanent worker
or deliberate conversion of the existing private staging scanner requires
a reviewed cutover plan; no additional paid service is created here.
Large synchronous requests still need a separate durable asynchronous
integration to preserve existing 100 MiB attachments and 2 GiB video limits.

### Hosted validation evidence, December 19, 2026 (New York)
Staging commit `731dfcea2b46b6fee620e102cfe588a9bbe367c0` was deployed to
`verifyd-upload-scanner-staging` as `dep-dcjjllgm7kps73afmor0` (instance
`5zczx`). All four candidate CI workflows passed. Render shell emitted:
- VERIFYD_HOSTED_GATE_SCANNER_SCOPE_PASS
- VERIFYD_HOSTED_GATE_PRODUCER_SCOPE_PASS
- VERIFYD_HOSTED_GATE_FLOW_PASS CIRCLE_ATTACHMENT
- VERIFYD_HOSTED_GATE_FLOW_PASS CLASSROOM_QUARANTINE
- VERIFYD_HOSTED_GATE_FLOW_PASS SAFETY_ROSTER_DOCUMENT
- VERIFYD_HOSTED_GATE_CLEANUP PASS
- VERIFYD_HOSTED_GATE_ROUNDTRIP_PASS

The hosted program used separate credential environments in child processes
within one private scanner container; the scanner evaluated six synthetic
files with real ClamAV. Both tokens were denied access to the three existing
app buckets and the production quarantine bucket. No real endpoint, account
or customer file was used. No production deploy or enforcement flag change.
