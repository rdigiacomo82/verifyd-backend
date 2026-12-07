"""Lock-screen delivery policy for authenticated school Safety events."""
import hashlib


def notice_class(kind, data):
    detail = (data or {}).get("safety_notice")
    if kind == "school_safety_principal_alert":
        return "all_clear" if detail == "all_clear" else "urgent"
    if kind in {"school_safety_live_escalation", "school_safety_live_alert"}:
        return "routine" if detail == "reply" else "urgent"
    if kind in {"school_safety_live_family_reply", "school_safety_test_alert",
                "school_safety_test_escalation", "school_safety_family_reply_test"}:
        return "routine"
    return None


def native_payloads(category, tag, ttl, expires_at, *, critical=False):
    # No student identity, text, school, or incident identifier on lock screens.
    text = {"urgent": "An urgent school safety notification requires your attention.",
            "routine": "Open VeriFYD Safety to view an update.",
            "all_clear": "Open VeriFYD Safety for the authorized all-clear."}[category]
    key = hashlib.sha256(tag.encode()).hexdigest()
    urgent = category == "urgent"
    aps = {"alert": {"title": "VeriFYD Safety", "body": text}, "sound": "default",
           "interruption-level": "time-sensitive" if urgent else "active"}
    if urgent and critical:
        aps.update({"sound": {"critical": 1, "name": "default", "volume": 1.0},
                    "interruption-level": "critical"})
    android = {"priority": "HIGH" if urgent else "NORMAL", "ttl": f"{ttl}s",
               "restricted_package_name": "com.verifyd.safety",
               "data": {"type": category, "key": key, "expires_at": str(expires_at)}}
    return {"aps": aps}, android
