"""Transport for Circle personal distress. No VoIP pushes or call-shaped payloads."""
import hashlib
import logging
import os
import re
import time

log = logging.getLogger(__name__)
PACKAGE = "com.verifyd.circle"


def notification(kind, reminder):
    if kind == "circle_distress_clear":
        return "ended", "A Circle distress incident has ended."
    if kind == "circle_distress":
        if reminder:
            return "reminder", "A Circle distress incident is still active."
        return "distress", "A trusted contact needs urgent assistance. Open Circle."
    raise ValueError("Unsupported Circle notice")


def apple_payload(state, body, critical):
    urgent = state == "distress"
    aps = {"alert": {"title": "VeriFYD Circle", "body": body}, "sound": "default",
           "interruption-level": "time-sensitive" if urgent else "active"}
    if urgent and critical:
        aps.update({"interruption-level": "critical", "sound": {"critical": 1, "name": "default"}})
    return {"aps": aps, "circle_notice": state}


def deliver(identity_id, kind, event_id, reminder, authorized):
    if os.getenv("VERIFYD_CIRCLE_NATIVE_DISTRESS_ENABLED") != "1":
        return
    state, body = notification(kind, reminder)
    key = hashlib.sha256(str(event_id).encode()).hexdigest()
    expires = int(time.time()) + 60
    for provider in (_apple, _android):
        try:
            provider(identity_id, state, body, key, expires, authorized)
        except Exception as exc:
            log.warning("Circle distress provider unavailable (%s)", type(exc).__name__)


def _apple(identity, state, body, key, expires, authorized):
    import httpx
    import trust_voice_native_calls as ios
    if not ios.configured() or PACKAGE not in ios.allowed_bundle_ids():
        return
    devices = [d for d in ios.active_devices(identity) if d["bundle_id"] == PACKAGE and d.get("alert_token_cipher")]
    if not devices:
        return
    jwt = ios._provider_token()
    with httpx.Client(http2=True, timeout=3) as client:
        for device in devices:
            if not authorized() or time.time() >= expires:
                return
            if device not in ios.active_devices(identity):
                continue
            token = ios._token_cipher().decrypt(device["alert_token_cipher"].encode()).decode()
            critical = device["critical_allowed"] and os.getenv("VERIFYD_CIRCLE_CRITICAL_ALERTS_APPROVED") == "1"
            host = "api.sandbox.push.apple.com" if device["environment"] == "sandbox" else "api.push.apple.com"
            response = client.post(f"https://{host}/3/device/{token}", headers={
                "authorization": "bearer " + jwt, "apns-topic": PACKAGE, "apns-push-type": "alert",
                "apns-collapse-id": key, "apns-expiration": str(expires)},
                json=apple_payload(state, body, critical))
            if response.status_code != 200:
                log.warning("Circle APNs alert rejected (%d)", response.status_code)


def _android(identity, state, body, key, expires, authorized):
    import httpx
    import trust_voice_android_calls as android
    project = os.getenv("VERIFYD_ANDROID_FIREBASE_PROJECT_ID", "")
    if not android.configured() or not re.fullmatch(r"[a-z0-9][a-z0-9-]{5,62}", project):
        return
    devices = [d for d in android.active_devices(identity) if d["package_name"] in android.CIRCLE_PACKAGES]
    if not devices:
        return
    bearer = android._access_token()
    with httpx.Client(timeout=3) as client:
        for device in devices:
            remaining = expires - int(time.time())
            if remaining <= 0 or not authorized():
                return
            if device not in android.active_devices(identity):
                continue
            msg = {"token": device["fcm_token"], "data": {"schema": "verifyd.circle.notice.v1",
                   "state": state, "key": key, "expires_at": str(expires)},
                   "android": {"restricted_package_name": device["package_name"],
                               "priority": "HIGH" if state == "distress" else "NORMAL", "ttl": f"{remaining}s"}}
            response = client.post(f"https://fcm.googleapis.com/v1/projects/{project}/messages:send",
                json={"message": msg}, headers={"Authorization": "Bearer " + bearer})
            if response.status_code == 404 and android._fcm_error_code(response) == "UNREGISTERED":
                android._invalidate_fcm_token(device)
            elif response.status_code != 200:
                log.warning("Circle FCM alert rejected (%d)", response.status_code)
