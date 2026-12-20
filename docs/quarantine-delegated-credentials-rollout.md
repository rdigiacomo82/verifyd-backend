# Scoped delegated quarantine consumer — staging candidate
No new permanent Cloudflare credential or worker HMAC key is required.
The production API's already-scoped R2 credential remains on that service.
The scanner's existing restricted key remains on that service. Workers receive
a session limited to GetObject/HeadObject for two exact quarantine objects
and two Ed25519 public-key pins only. The backend's long-lived secret is not
copied. The descriptor is stored with NX and a TTL in the existing private
Redis, not in RQ arguments or responses. It carries an asymmetric proof of job,
owner, filename, flow, expiry and credential binding. The scanner's proof is
emitted **only** for delegated jobs; small synchronous requests keep their
existing HMAC-only record. Workers require the public result signature, exact
version/digest, successful verdict and expiration before staging bytes.

Official reference:
https://developers.cloudflare.com/r2/api/s3/temporary-credentials/
https://developers.cloudflare.com/r2/examples/authenticate-r2-temp-credentials/

Live preflight with existing producer and scanner: synthetic fixture read
permitted; other object, listing, other bucket and conditional write denied;
authenticated scanner result read; cleanup succeeded. Missing result returned
404 using the temporary read permission, so pending is distinguished from
permission failure. No customer data or permanent credential was exposed.
The two public pins were derived on the API and saved on both current Render
workers without triggering redeploys. Pins alone cannot sign or access files.

Rollout:
1. Keep all VERIFYD_QUEUE_QUARANTINE_* flags off until CI and combined-main
   regression validation passes. Existing application paths are unchanged.
2. Deploy compatible backend and workers; verify public pins and worker identity.
   Deploy reviewed scanner image separately, with large mode still off.
3. Validate a synthetic delegated small upload end to end using a test job;
   verify the exact public proofs, pending/blocked verdicts, scope failure,
   expiry, replay, worker restart and no raw publication.
4. Capacity-test 33–500 MiB fixtures and normal small upload latency on the
   production-sized private scanner before enabling large mode. No changes to
   current upload limits or any billing/quota logic are authorized by the draft.
5. Only after the full tests pass, enable the delegated/consumer flags and one
   reviewed flow at a time. No permanent consumer key fallback is provided.
   Failed/expired or missing results fail closed. Worker only has read access;
   quarantine objects expire through the existing bucket lifecycle. Confirm
   lifecycle and capacity before high-volume activation.

Outstanding: durable delayed-job retry/idempotency, owner permission revocation
at release time, queue priority/capacity, 2 GiB flows, externally retrieved mail,
archived release guards, and actual signed-in application tests. Do not activate
the queue switches solely because the credential preflight and unit tests pass.
