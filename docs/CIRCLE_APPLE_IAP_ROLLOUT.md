# Circle StoreKit billing

Circle for iOS (Apple app 6826285833, bundle `com.verifyd.circle`) uses the
monthly `com.verifyd.circle.monthly` product. Show the localized StoreKit price.
The US price in App Store Connect is USD 4.99 per month. The manual App Store
release gate belongs to the owner. Approval does not flip any server switch.

## TestFlight and App Review

Keep `VERIFYD_CIRCLE_APPLE_IAP_ENABLED` unset during review. The restricted
sandbox requires all of the following.

- `VERIFYD_CIRCLE_APPLE_REVIEW_SANDBOX_ENABLED=1`
- `VERIFYD_CIRCLE_APPLE_IAP_NOTIFICATIONS_ENABLED=1`
- `VERIFYD_CIRCLE_APPLE_ROOT_CERT_PATHS` pointing to the pinned Apple G3 root
- An enabled verified reviewer identity or an explicit backend identity ID in
  `VERIFYD_CIRCLE_APPLE_IAP_SANDBOX_ACCOUNT_IDS`. Never commit IDs or session data.

Open Circle from TestFlight. On the signed-in home screen select **Circle All
Access — Subscription & Restore**. Confirm the localized monthly price. First
cancel and verify no charge or access. Subscribe only on Apple's test sheet.
After **Apple subscription verified and active**, tap **Restore Purchases** on
the same Apple and Circle accounts and verify **Apple subscription restored**.
Reopen Circle to check status. Do not use the reviewer account for internal QA.
A test purchase can leave a reviewer unable to exercise checkout.

The hosting origin is https://verifyd-backend.onrender.com. Authenticated
`GET /trust-voice/apple-iap/config` checks verifier availability. Authenticated
`GET /trust-voice/apple-iap/status` returns entitlement, environment and expiry.
Both purchase and restore submit one Apple-signed transaction at a time to
`POST /trust-voice/apple-iap/verify`. HTTP 200 alone does not confirm a restore.
Match the active response, event times and device outcome. The verifier checks
Apple signatures, bundle, product, environment and ownership before persistence.
The original transaction is bound to one identity per environment.

## Apple notifications and recovery

Set both Version 2 URLs in App Store Connect to
`https://verifyd-backend.onrender.com/trust-voice/apple-iap/notifications`.
The public endpoint verifies Apple signatures. Only a signed TEST may be
acknowledged for a disabled purchase environment. The endpoint never trusts
a client-supplied paid flag. A notification by itself cannot assign a new owner.

Use a private In-App Purchase key from App Store Connect, separate from the
App Store Connect distribution key. Install the .p8 as a service-specific Render
secret file named `circle-iap.p8`. Set the following in the service environment.

- `VERIFYD_CIRCLE_APPLE_SERVER_KEY_PATH=/etc/secrets/circle-iap.p8`
- `VERIFYD_CIRCLE_APPLE_SERVER_KEY_ID` to its Key ID
- `VERIFYD_CIRCLE_APPLE_SERVER_ISSUER_ID` to the issuer UUID

Do not put receipts, identifiers, tokens or private keys in logs, source, chat,
screenshots or support tickets. Keep a protected backup of the one-time download.

Choose one environment with `VERIFYD_CIRCLE_APPLE_RECONCILE_ENVIRONMENT`
(`Sandbox` or `Production`). Leave all jobs off until credentials are installed.
For a single notification delivery test, set
`VERIFYD_CIRCLE_APPLE_TEST_NOTIFICATION_RUN` to a unique nonsecret label
(letters, digits, dash or underscore, 1–48 characters). The backend reserves the
label per environment across all replicas before sending one Apple TEST. Check
for `circle_apple_probe Sandbox verified_delivery` or its Production equivalent
and a matching webhook success. Remove the label after the test. Investigate any
failure before requesting another test. For a manual invocation, use
`python -m circle_apple_probe --send-test` without the startup trigger.

`VERIFYD_CIRCLE_APPLE_RECONCILE_MODE` defaults to `off`. In `check`, the
coordinated hourly worker asks Apple for existing owners only and verifies both
signed transaction and renewal data. It leaves entitlements unchanged. It skips
non-allowlisted Sandbox identities. Ensure `checked` is positive for a known test
owner, with `failed=0`. In `apply`, it also records verified missing transactions
and revocations. A signed refund reversal is required to lift a recorded refund.
Review failed checks, mismatched owners, unknown legacy revocations and unexpected
zero counts. Each hourly pass is limited to 50 minutes. The job stops on Apple
authentication or rate errors. Review coverage before scaling beyond that window.
The optional standalone command is `python -m circle_apple_reconcile`.

## Before production checkout

1. Confirm the Paid Apps Agreement, tax and bank statuses, product, region,
   review approval, release terms and displayed StoreKit price in App Store Connect.
2. Collect genuine Sandbox evidence for buy, restore, cancel, relaunch, renewal,
   expiry and refund. Verify the Sandbox and Production TEST deliveries separately.
   Isolated CI exercises the SDK, database and simulated events only.
3. Verify the owner-approved paid features against server-derived Production access.
   This change leaves existing calling, legacy subscribers and other apps untouched.
   It does not introduce a blanket paywall. Keep Billing Grace Period and Family
   Sharing off unless those policies and their entitlement rules are implemented
   and tested. Grace status is flagged for investigation without extending access.
4. Remove internal sandbox allowances when testing ends. Keep the scoped reviewer
   route available as needed for review. Do not reuse a sandbox entitlement in
   a production feature check. Account deletion does not cancel an Apple plan.
5. Only for an authorized launch, enable production checkout via
   `VERIFYD_CIRCLE_APPLE_IAP_ENABLED=1`, configure Production reconciliation and
   validate the resulting config, status, webhooks and job outcomes. Separately
   release the approved app manually. Monitor failures and customer access.
   An emergency shutdown of the master flag also affects production status and
   notification handling. Avoid cutting off existing paid customers.
