# Upload isolation / malware admission: opt-in integration candidate

This change is **not production enforcement**. All `VERIFYD_UPLOAD_SCAN_<FLOW>`
flags default to `0`; no scanner connection is attempted when disabled. Existing
application authorization, accepted file types, success responses, plans,
recipient checks, and storage destinations are unchanged in ordinary operation.
There is no database migration and no frontend or native app change. Do not set
any flags on production until the gates below are satisfied.

## Covered entry points

| Flow switch suffix | Existing upload or input | Applications |
|---|---|---|
| CIRCLE_ATTACHMENT | Conversation attachments (including shared messaging) | Circle, shared communication in other apps |
| CIRCLE_EMAIL | Direct Circle file upload | Circle |
| PROFILE_MEDIA | Identity picture/logo | Shared identity, including Handle |
| VOICEMAIL_GREETING | Greeting audio upload | Shared communications |
| CLASSROOM_QUARANTINE | Assignment attachments | Classroom |
| SAFETY_ROSTER_DOCUMENT | Principal/admin roster PDF and DOCX | Safety |
| VIDEO, PHOTO, AUDIO | Media verification uploads | Video, shared verification |
| DOCUMENT, DOCS_BULK, TRUST_MAIL | Document, bulk ZIP, mail certification | Docs |
| WIDGET_VIDEO | Enterprise widget upload | Shared video verification |
| VERIFY_SEAL | Certified PDF file verification | Docs |

Therapy library currently receives structured editable text, not a server file
upload. Its existing text moderation/privacy controls are separate; confirm the
latest frontend's local import path and any direct-to-storage traffic. Shared
profile and conversation gates cover only requests that pass their actual API
routes. There is no claim of complete app-by-app coverage or live antivirus.

## Behavior and security boundary

When an explicitly enabled flow receives a file, before its existing parser,
queue or durable storage write, the API sends bytes (no identity, filename or
storage credentials) to a deployment-configured HTTPS scanner origin. Immutable
byte payloads or an exclusive owner-only staging file are used; the latter is
rechecked after scanning and must remain private to the application process.
The response must bind both SHA-256 and exact length and indicate `no_detection`.
That is not a guarantee of safety. A blocked verdict results in HTTP 422;
unknown, malformed, unavailable, busy, mismatched, or timed-out response results
in HTTP 503. Files above 32 MiB (and empty files) cannot be accepted by enabled
flows. Legacy rejected staging files are deleted. Classroom stays quarantined,
with no preview, download or release. The bucket guard also rejects configured
shared production buckets; IAM isolation must be independently confirmed.

One concurrent scan per API process; scanner also accepts only one request.
HTTPS verification, configured private CA if necessary, no redirects, no ambient
proxies, bounded response, connection and total deadlines. No user data is used
in CI. Do not use a public antivirus or AI analysis API. Application authorization
is separate from scanning. Do not communicate a file as 'safe' after a scan.

## Required before any production activation

- Provision a separate scanner in an isolated network, with dedicated service
  authentication and TLS to its HTTPS ingress. No application secrets, access to
  production DB/queue/R2 or mail providers, public URL, host mounts, or arbitrary
  egress. A private Render service on the production workspace/region shares a
  network with other services, so that alone is NOT sufficient isolation. Use a
  separate network with a narrowly authenticated gateway. The existing scanner
  container does not terminate TLS itself; provision a private TLS ingress or
  equivalent verified transport. Do not turn off certificate verification.
- Set `VERIFYD_UPLOAD_SCANNER_ORIGIN` to that approved HTTPS origin and set
  `VERIFYD_UPLOAD_SCANNER_TOKEN` to a dedicated strong secret on the API;
  corresponding scanner `UPLOAD_SCANNER_TOKEN` must match. Optional
  `VERIFYD_UPLOAD_SCANNER_CA_FILE` points to an authorized private CA file.
  Never record these values in source control, application requests or reports.
- Confirm updated ClamAV definitions, non-root sandbox, CPU/RAM/time quotas,
  bounded scratch retention, failed signature refresh behavior, archive and
  encrypted-file rejection, and no production secret access. Test synthetic
  benign and EICAR samples, altered digest, bad TLS/credentials, scanner outage,
  concurrent requests, and cleanup. Monitor aggregate service status only.
- Use staging identities, isolated synthetic storage, and test user A vs B:
  unrelated download, shared conversation access, revoked access, Classroom
  membership, school role, Docs package ownership, expired link, account deletion.
  Test iOS, Android and web. Existing auth and ACL logic is not changed by this PR.
- Test upload latency and proxy timeout; one scan may take up to 155 seconds.
  Do not turn on an upload flow with existing entitlement limits above 32 MiB
  until a capacity-tested asynchronous private quarantine/scan pipeline accepts
  its full legitimate size range. No asynchronous pipeline or durable file
  release/status store is added here. Start with small synthetic profile/roster
  files, then carefully test Classroom and attachments. Maintain all seven apps'
  existing features during rollout.
- Inbound Resend/Hostinger attachments, link-fetched media, provider recordings,
  existing stored objects, Lens, alternate direct-to-storage paths and downstream
  parser isolation require separate coverage. Existing inbound mail can hold a
  transaction during provider fetch; do NOT add a long synchronous scan there.
  Design an isolated deferred delivery/quarantine pipeline. Existing unscanned
  mail warnings and existing Classroom no-download policy must not be removed.
- Production rollback: set **only the affected lane** to 0 to restore its old
  behavior, after explicit incident/security decision; never silently claim that
  disabled lanes are scanned. If scanner failure is ongoing, prefer holding new
  uploads for that lane rather than bypassing an already enabled scan. Preserve
  signed releases, existing files and existing authorization. Use a monitored
  deployment window and verify calls, emergency alerts and sign-in continuity.

## Other outstanding controls

Keep PostgreSQL external IP access unchanged until every direct client and backup
path is identified. Verify backup encryption and restore in an isolated system.
Review actual Firebase rules with an authorized live project connection; do not
change push registration or client rules based only on a saved snapshot. Review
GitHub branch protection / push protection before requiring checks; do not lock
out current automation. Hostinger's protected Vite configuration needs the
provider's production diagnostic correction; do not bypass its protection.
