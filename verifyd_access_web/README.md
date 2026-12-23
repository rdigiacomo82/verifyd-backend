# Circle and Therapy account access

The host loads /trust-voice/access/assets/v1/access.js using anonymous CORS with integrity sha384-0dPjNzpRWOM4KRivqWi/jRcHobTB1bnjO/1299V94/aIAtRpXVYe1Nw8NfPKrcwI. Run npm ci and npm run build in this folder. Keep each deployed version available while clients pin its digest. Third-party notices are in notices.txt.

Call window.VeriFYDAccess.open with app (circle or therapy), mode (login, manage, activate), signal and only the relevant callbacks. Abort on account, call or route changes. Only manage accepts an authenticated token. Register after a fresh email challenge, then create a discoverable passkey with required user verification. Registration and login share the vfvid.com relying party across both apps. Use onSuccess for the normal authenticated session path and onActivated(email) to return to regular sign-in. No automatic sign-in after activating a reservation.

Video is opt-in and processed on this device. Model and runtime downloads are pinned by hash. Gaze selects the passkey action. The server validates the passkey and never accepts gaze as an identity. Email remains available. Configure VERIFYD_PASSKEYS_ENABLED=0 or VERIFYD_RESERVED_HANDLE_ACTIVATION_ENABLED=0 to independently disable new entry points. Existing account and session paths remain available.

Run python -m unittest discover -s tests -p 'test_trust_voice_access.py' and the same with test_reserved_handle_activation.py. For device checks, enroll once after email sign-in, sign out and sign in from both apps. Check the camera stops on cancel, changing page and switching to a call. Verify email fallback and revocation. Use isolated accounts only.
