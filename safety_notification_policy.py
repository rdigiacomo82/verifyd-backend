"""Lock-screen delivery policy for authenticated school Safety events."""
import hashlib
import re


def notice_class(kind, data):
    if kind == "school_safety_scheduled_notice":
        return "scheduled_test" if (data or {}).get("scheduled_test") is True else "routine"
    detail = (data or {}).get("safety_notice")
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
    text = {"urgent": "Open VeriFYD Safety now for current instructions.",
            "scheduled_test": "Scheduled TEST only. Open Safety for the exercise notice.",
            "routine": "Open VeriFYD Safety to view an update.",
            "drill": "District drill only. Open VeriFYD Safety for exercise instructions.",
            "message": "You have a new Safety message. Open the app to view it.",
            "all_clear": "Check the related alert in VeriFYD Safety. Other alerts may still be active.",
            "school_media": "Incoming school communication. Open VeriFYD Safety to listen."}[category]
    key = hashlib.sha256((("all_clear:" + tag) if category == "all_clear" else tag).encode()).hexdigest()
    time_sensitive = category in {"urgent", "all_clear"}
    aps = {"alert": {"title": "VeriFYD Safety — DISTRICT DRILL" if category == "drill" else "VeriFYD Safety", "body": text}, "sound": "default",
           "interruption-level": "time-sensitive" if time_sensitive else "active"}
    # Match the iOS content extension. The system alert remains useful on
    # older builds and when the user doesn't expand the notification.
    if category == "urgent":
        aps["category"] = "VERIFYD_SAFETY_URGENT"
        aps["alert"]["title"] = "Urgent Safety alert"
        aps["sound"] = "verifyd_emergency_v2.wav"
    elif category == "all_clear":
        aps["category"] = "VERIFYD_SAFETY_ALL_CLEAR"
        aps["alert"]["title"] = "All Clear update"
        aps["sound"] = "verifyd_all_clear.wav"
    if category == "urgent" and critical:
        aps.update({"sound": {"critical": 1, "name": "default", "volume": 1.0},
                    "interruption-level": "critical"})
    android = {"priority": "HIGH" if category in {"urgent", "all_clear"} else "NORMAL", "ttl": f"{ttl}s",
               "restricted_package_name": "com.verifyd.safety",
               "data": {"type": "routine" if category in {"message","school_media","drill","scheduled_test"} else category, "key": key, "expires_at": str(expires_at)}}
    # Older Safety builds display a normal generic update. Newer builds use
    # the dedicated message notification channel, never the VoIP channel.
    if category == "scheduled_test":
        aps["alert"]["title"] = "VeriFYD Safety — TEST"
        android["notification"] = {"title": "VeriFYD Safety — TEST", "body": text,
                                   "channel_id": "school-updates", "visibility": "PUBLIC",
                                   "tag": key}
    if category in {"message","drill","scheduled_test"}:
        android["data"]["notice"] = category
    # School broadcasts reuse the original ssbc_ parent tag on an authorized
    # all-clear. Link only that alert without changing either push key.
    school_broadcast = bool(re.fullmatch(r"verifyd-broadcast-ssbc_[0-9a-f]{32}", tag))
    if category == "all_clear" and school_broadcast:
        android["data"]["clears_key"] = hashlib.sha256(tag.encode()).hexdigest()
    apple = {"aps": aps}
    if time_sensitive:
        # Only opaque routing data. Never forward an entire provider payload.
        metadata = {"type": category, "key": key, "expires_at": str(expires_at)}
        if school_broadcast:
            # Keep the visible alert and sound. Let iOS wake Safety to collect
            # the card token at start, or verify the matching end without it.
            aps["content-available"] = 1
            aps["alert"]["title"] = ("🟢 Authorized All Clear" if category == "all_clear"
                                     else "🔴 Urgent school alert")
        if "clears_key" in android["data"]:
            metadata["clears_key"] = android["data"]["clears_key"]
        apple["verifyd_safety"] = metadata
    return apple, android
