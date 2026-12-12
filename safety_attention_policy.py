"""Bounded school emergency attention reminders. Default off, explicit school scope.
No runtime OS bypass, no new recipient permissions, no routine or all-clear repetition.
"""
import os

def attention_schools():
    if os.getenv("VERIFYD_SAFETY_PERSISTENT_ALERTS_ENABLED", "").strip().lower() not in {"1","true","yes","on"}:
        return []
    # No wildcard; operator must explicitly name schools approved for this pilot.
    return sorted({s.strip() for s in os.getenv("VERIFYD_SAFETY_PERSISTENT_ALERT_SCHOOL_IDS", "").split(",") if s.strip() and s.strip() != "*"})

def attention_enabled(school_id, category):
    return category in {"lockdown","fire","shelter","medical","other"} and str(school_id) in attention_schools()

# At most 8 total attempts, ideally t=0,15,30,60,120,180,240,300s.
# 6 minute hard claim/preflight window allows small scheduler delays.
# Claim transactions prevent concurrent workers from repeating the same slot.
