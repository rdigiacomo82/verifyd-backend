"""Lock-screen delivery policy for authenticated school Safety events."""
import hashlib
import re


def notice_class(kind, data):
    detail = (data or {}).get("safety_notice")
    if kind == "school_safety_scheduled_notice":
        return "scheduled_test" if (data or {}).get("scheduled_test") is True else "routine"
    if kind == "school_safety_principal_alert":
        if (data or {}).get("district_drill") is True:
            return "drill"
        return "all_clear" if detail == "all_clear" else "urgent"
    if kind in {"school_safety_live_escalation", "school_safety_live_alert"}:
        return "message" if detail == "reply" else "urgent"
    if kind in {"school_safety_live_family_reply", "school_safety_family_reply_test"}:
        return "message"
    if kind == "school_safety_test_alert" and detail == "reply":
        return "message"
    if kind in {"school_safety_test_alert", "school_safety_test_escalation"}:
        return "routine"
    return None


def native_payloads(category, tag, ttl, expires_at, *, critical=False):
    # No student identity, text, school, or incident identifier on lock screens.
    text = {"urgent": "An urgent school safety notification requires your attention.",
            "routine": "Open VeriFYD Safety to view an update.",
            "scheduled_test": "Scheduled TEST only. Open Safety for the exercise notice.",
            "drill": "District drill only. Open VeriFYD Safety for exercise instructions.",
            "message": "You have a new Safety message. Open the app to view it.",
            "all_clear": "Open VeriFYD Safety for the authorized all-clear.",
            "school_media": "Incoming school communication. Open VeriFYD Safety to listen."}[category]
    key = hashlib.sha256((("all_clear:" + tag) if category == "all_clear" else tag).encode()).hexdigest()
    urgent = category == "urgent"
    aps = {"alert": {"title": {"drill": "VeriFYD Safety — DISTRICT DRILL", "scheduled_test": "VeriFYD Safety — TEST"}.get(category, "VeriFYD Safety"), "body": text}, "sound": "default",
           "interruption-level": "time-sensitive" if urgent else "active"}
    # iOS falls back to its default sound if an older app lacks the resource.
    # Keep routine messages and Android delivery unchanged.
    if category == "urgent":
        aps["sound"] = "verifyd_emergency_v2.wav"
    elif category == "all_clear":
        aps["sound"] = "verifyd_all_clear.wav"
    if urgent and critical:
        aps.update({"sound": {"critical": 1, "name": "default", "volume": 1.0},
                    "interruption-level": "critical"})
    android = {"priority": "HIGH" if category in {"urgent", "all_clear"} else "NORMAL", "ttl": f"{ttl}s",
               "restricted_package_name": "com.verifyd.safety",
               "data": {"type": "routine" if category in {"message","school_media","drill","scheduled_test"} else category, "key": key, "expires_at": str(expires_at)}}
    # Older Safety builds display a normal generic update. Newer builds use
    # the dedicated message notification channel, never the VoIP channel.
    if category in {"message","drill","scheduled_test"}:
        android["data"]["notice"] = category
    if category == "scheduled_test":
        android["notification"] = {"title": "VeriFYD Safety — TEST", "body": text,
                                   "channel_id": "school-updates", "visibility": "PUBLIC",
                                   "tag": key}
    # School broadcasts reuse the original ssbc_ parent tag on an authorized
    # all-clear. Link only that Android alert without changing either push key.
    if category == "all_clear" and re.fullmatch(r"verifyd-broadcast-ssbc_[0-9a-f]{32}", tag):
        android["data"]["clears_key"] = hashlib.sha256(tag.encode()).hexdigest()
    return {"aps": aps}, android
