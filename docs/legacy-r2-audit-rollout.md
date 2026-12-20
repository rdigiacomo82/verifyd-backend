# Legacy R2 coverage — maintenance-only rollout candidate

December 19, 2026 private storage metadata inventory: 945 objects in the
media bucket (940 certification outputs/packages, 4 raw uploads, 1 installer),
38 in the private communications bucket (7 Circle email, 24 conversation,
7 recording objects), none in the private Docs or two quarantine buckets.
No public R2 development endpoint or custom domain was configured on any of
these buckets. The object counts are a snapshot, not a scan result. This
runner covers existing media/Docs and recording prefixes; it excludes
conversation/email objects which have separate owner-bound audit tools,
and it never reads the scanner quarantine buckets.

A dry-run is metadata-only:
    python -m upload_scanner.legacy_r2_audit --bucket verifyd-videos

The bounded inspection mode is disabled by default. It requires the existing
production backend identity, existing production private scanner transport,
and explicit VERIFYD_UPLOAD_SCAN_LEGACY_R2_AUDIT=1 in that backend. Only after
isolated tests and a monitored low-traffic validation, an operator may run:
    python -m upload_scanner.legacy_r2_audit --bucket verifyd-videos --inspect --limit 4

No original file is modified or deleted. The operator-only database ledger
stores a hashed object key and version, content digest, byte length, verdict,
and timestamp; the exact whole immutable bytes are inspected. The scanner
does not receive an original object name or production-bucket credentials.
Existing receive/download behavior is unchanged. A no-detection record
expires for re-audit after 30 days; blocked-by-policy records are retained
for review, never automatically overturned. Failed, missing, changed or
unsupported objects have no positive verdict. A single batch has a maximum
of eight new scans and pauses before the next; do not run parallel batches.
Do not set the flag or schedule an unattended job just because unit tests pass.

18 listed objects across the media and voice buckets exceeded the 32 MiB
currently deployed scanner limit (including the installer). Do not truncate
or split them or impose a lower app upload limit. Use the deferred whole-file
scanner design after capacity, queue priority, and private consumer credential
validation; existing 2 GiB entrypoint limits require additional tests. The
ledger is evidence only: add authorization-aware release guards in the
appropriate app routes before claiming legacy download enforcement. Old
signed URLs, Redis fallback, profile-media database blobs, externally fetched
files, and provider recordings still require specific checks; no original
storage ACLs are changed by this candidate.


## Large archive inspection (32–500 MiB; candidate)

The separate `--large-only` mode streams one immutable object snapshot at a
time through private disk scratch and the existing signed quarantine mailbox.
It never loads a whole large file into application RAM. It is operator-only,
requires the existing audit flag plus a process-local explicit
`VERIFYD_UPLOAD_SCAN_LEGACY_R2_LARGE=1`, and records a definitive result only
when the signed result matches exact bytes and the source version is unchanged.
An advisory session lock prevents concurrent maintenance batches across API
instances. Timeout/inconclusive results do not become a clean verdict.
No source object is deleted or changed; temporary mailbox objects are cleaned
after a verified result or expire via existing lifecycle.

After verifying live scanner large mode, low traffic and available disk:

    python -m upload_scanner.legacy_r2_audit --bucket verifyd-trust-voice-private --large-only
    VERIFYD_UPLOAD_SCAN_LEGACY_R2_LARGE=1 python -m upload_scanner.legacy_r2_audit --bucket verifyd-trust-voice-private --large-only --inspect

Do not run multiple batches in parallel or activate new application upload
lanes based on archive tests. Files above 500 MiB, unreviewed paths, and the
existing 2 GiB upload capability remain outside the verified envelope.
