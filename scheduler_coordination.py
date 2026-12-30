"""Cross-process coordination for periodic background work.

PostgreSQL session advisory locks serialize a named tick without relying on
Redis availability/eviction. Existing transactional outbox claims remain
mandatory: this is not an exactly-once external delivery guarantee.
"""
import hashlib
from database import get_db

_ALLOWED = frozenset({
    "keepalive", "voice-push", "school-mail", "school-incident",
    "school-escalation", "principal-alert", "school-broadcast", "school-test-live-media", "school-family-line",
})

def _key(name):
    if name not in _ALLOWED:
        raise ValueError("Unknown scheduler name")
    return int.from_bytes(hashlib.sha256(("verifyd:scheduler:v1:" + name).encode()).digest()[:8], "big", signed=True)

def run_coordinated(name, callback, *, min_interval=0):
    """Run one bounded tick or return None when another node owns it.

    A durable minimum interval is used only for best-effort keepalive.
    A crash after reserving that interval can skip one ping, never an
    incident delivery. Delivery workers retain their existing outbox retries.
    """
    key = _key(name)
    if min_interval and (name != "keepalive" or not 1 <= min_interval <= 480):
        raise ValueError("Only keepalive may reserve a durable interval")
    with get_db() as conn:
        cur = conn.cursor()
        acquired = None
        try:
            cur.execute("SELECT pg_try_advisory_lock(%s) AS acquired", (key,))
            acquired = bool(cur.fetchone()["acquired"])
            conn.commit()
            if not acquired:
                return None
            if min_interval:
                # Serialized by the same keepalive session lock.
                cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_scheduler_ticks (
                    name TEXT PRIMARY KEY, next_run_at TIMESTAMPTZ NOT NULL)""")
                cur.execute("""INSERT INTO verifyd_scheduler_ticks(name,next_run_at)
                    VALUES (%s,clock_timestamp()+(%s*INTERVAL '1 second'))
                    ON CONFLICT(name) DO UPDATE SET next_run_at=EXCLUDED.next_run_at
                    WHERE verifyd_scheduler_ticks.next_run_at<=clock_timestamp()
                    RETURNING name""", (name, min_interval))
                reserved = cur.fetchone() is not None
                conn.commit()
                if not reserved:
                    return None
            return callback()
        finally:
            # Never return a pooled session with a held advisory lock, even
            # when a provider callback or SQL command raises.
            try:
                if acquired is None:
                    # Ambiguous acquisition (e.g. lost response): discard session.
                    conn.close()
                else:
                    conn.rollback()
                if acquired:
                    cur.execute("SELECT pg_advisory_unlock(%s) AS released", (key,))
                    if not cur.fetchone()["released"]:
                        raise RuntimeError("Scheduler lock was lost")
                    conn.commit()
            except Exception:
                conn.close()
                raise
