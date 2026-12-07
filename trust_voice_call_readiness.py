"""First-party, authenticated, read-only call delivery readiness.
A registered endpoint is not evidence of actual notification or media delivery.
Never return device identifiers, push tokens, account handles or credentials.
"""
import logging
import os
log = logging.getLogger("verifyd.call_readiness")

def inspect_route(enabled, configured, allowed, devices):
    try:
        if not enabled():
            return {"state": "disabled", "eligible": False}
        if not allowed():
            return {"state": "not_eligible", "eligible": False}
        if not configured():
            return {"state": "not_configured", "eligible": False}
        count = len(devices())
        return {"state": "registered" if count else "no_valid_registration",
                "eligible": bool(count), "registration_count": count}
    except Exception:
        log.warning("Call delivery readiness lookup failed")
        return {"state": "lookup_unavailable", "eligible": False}

def for_identity(identity):
    import trust_voice_native_calls as ios
    import trust_voice_android_calls as android
    import trust_voice_push as web
    from trust_voice_signaling import _incoming_call_push_pilot_enabled
    identity_id = str(identity["id"])
    return {
        "web": inspect_route(web._enabled, web._configured,
                              lambda: _incoming_call_push_pilot_enabled(identity),
                              lambda: web._active_subscriptions(identity_id)),
        "ios": inspect_route(ios.enabled, ios.configured,
                              lambda: ios.pilot_allowed(identity),
                              lambda: ios.active_devices(identity_id)),
        "android_audio": inspect_route(android.enabled, android.configured,
                              lambda: android.pilot_allowed(identity),
                              lambda: android._devices_for_call(identity_id, "audio")),
        "android_video": inspect_route(
            lambda: android.enabled() and os.getenv("VERIFYD_ANDROID_NATIVE_VIDEO_ENABLED") == "1",
            android.configured, lambda: android.pilot_allowed(identity),
            lambda: android._devices_for_call(identity_id, "video")),
        "physical_ringing_verified": False,
    }
