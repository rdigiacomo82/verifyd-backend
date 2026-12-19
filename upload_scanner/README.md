# VeriFYD isolated upload scanning candidate

This directory is a standalone pilot. Do not use it as the production API's
Dockerfile, route public traffic to it, place production secrets in it, or send
real customer data to it during validation. No running application is connected
to this service by this commit. The existing upload routes stay available.

## What the legacy upload patch does

Seven existing media/document/bulk/widget intake flows now generate their local
staging filename from a server-generated job ID and bounded suffix, use an
exclusive owner-only file creation mode, and store a normalized user filename
only as metadata. Existing size limits, queue IDs, routes, storage decisions,
cleanup and response contracts are maintained. This does not isolate detector
processes, prevent all malicious content, or enforce antivirus scanning.

## Separate scanner validation

Build from the repository root using the standalone Dockerfile:

```sh
docker build -f upload_scanner/Dockerfile -t verifyd-upload-scanner-test .
```

Use a dedicated, randomly generated test-only UPLOAD_SCANNER_TOKEN (minimum
32 characters) supplied as an environment secret. Start the scanner on a
loopback-only port for synthetic tests. It must not receive database, R2,
Resend, Firebase, or production API credentials. The service is intended for
one scan at a time and a 32 MiB pilot maximum. Larger uploads cannot be marked
scanned by this pilot. It requires valid, fresh antivirus definitions and treats
engine errors as inconclusive. A clean engine exit is reported as no_detection,
not proof of safety. Signature age and archive/encryption/scan limits must be
verified with the actual installed ClamAV engine.

Validate with benign samples, the standard harmless EICAR antivirus test file,
encrypted/archive-limit cases, stale/unavailable definitions, oversize,
incorrect length, timeouts, concurrent requests, and credential failures.
Confirm scratch files are removed and no content or auth tokens enter logs.
Unit tests mock engine results; they do not substitute for an actual ClamAV
smoke test. Perform container security scanning and verify package and signature
updates. Do not expose the scanner publicly or use it for live data until this
validation succeeds. A private Render service is a candidate, not by itself
a complete containment boundary: verify network isolation from production,
egress policy, resource limits, operating-system privileges and secret scope.
If those cannot be enforced, use a separately isolated environment.

## Rollout and scope

1. Keep existing production attachments and processing available while validating
   the standalone scanner with synthetic data. No new live scans yet.
2. Preserve Classroom's existing separate quarantine and no-download policy;
   verify actual storage feature flags and credentials before changing it.
3. For Circle messages/email and other shared attachments, design a bounded
   private quarantine pipeline: authenticated ownership/recipient ACL, object
   version/hash binding, explicit pending/blocked/inconclusive states, separate
   IAM-scoped credentials, content-disposition, retention and deletion. A scan
   result alone cannot authorize a recipient. Do not automatically release bytes
   that were changed, incomplete, never scanned or failed scanning.
4. Profile pictures, voicemail, student roster imports, legacy certificated
   media and Docs ZIP processing have existing size/type or extraction controls,
   but still need independent parsing-resource limits and per-job containment.
   Large media needs a different capacity-tested pipeline.
5. Therapy public-resource contributions currently submit structured editable
   text; verify all resource-import client paths and keep server-side schema,
   privacy, rate limits and moderation. Do not introduce upload of patient data
   or send user files to external AI services for malware checks.
6. Enable enforcement only after service-specific compatibility, privacy,
   recipient access, cleanup and outage tests, including Android/iOS, with
   rollback and health monitoring. Never silently label unscanned files safe.

No database schema change, frontend change, production setting, R2 permission,
or application deployment is required for this candidate.
