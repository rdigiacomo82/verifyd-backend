"""Optional Circle-only hourly checks and one-shot notification delivery tests.

Off unless an operator explicitly selects an environment and a job. No new
Render services, no public endpoints and no billing setting changes.
"""
from contextlib import asynccontextmanager
import logging
import os
import re
import subprocess
import sys
import threading

log = logging.getLogger("verifyd.circle.apple_jobs")
P = "VERIFYD_CIRCLE_APPLE_"


def _settings():
    env = os.getenv(P+"RECONCILE_ENVIRONMENT", "")
    mode = os.getenv(P+"RECONCILE_MODE", "off")
    run = os.getenv(P+"TEST_NOTIFICATION_RUN", "")
    if mode == "off" and not run:
        return None
    if (env not in ("Sandbox", "Production") or mode not in ("check", "apply", "off")
            or (run and not re.fullmatch("[A-Za-z0-9_-]{1,48}", run))):
        raise ValueError("invalid_circle_job")
    return env, mode, run


def _reserve(iap, name, once):
    # Atomic database lease across processes and deployments. Never hold a
    # pooled connection during an Apple request. Reserve before sending a TEST.
    with iap.get_db() as conn:
        cur = conn.cursor()
        cur.execute("""CREATE TABLE IF NOT EXISTS circle_apple_job_ticks (
            task TEXT PRIMARY KEY, next_at TIMESTAMPTZ NOT NULL)""")
        cur.execute("""
            INSERT INTO circle_apple_job_ticks(task,next_at)
            VALUES (%s,clock_timestamp()+INTERVAL '1 hour')
            ON CONFLICT(task) DO UPDATE SET next_at=EXCLUDED.next_at
            WHERE NOT %s AND circle_apple_job_ticks.next_at <= clock_timestamp()
            RETURNING task
        """, (name,once))
        return cur.fetchone() is not None


def _tick(iap, settings):
    env, mode, run = settings
    if run and _reserve(iap, f"test:{env}:{run}", True):
        _invoke("circle_apple_probe", 150, "--send-test")
    if mode != "off" and _reserve(iap, f"reconcile:{env}:{mode}", False):
        if env not in iap._verification_environments() or not iap._configured():
            raise ValueError("circle_billing_dormant")
        iap._schema()
        _invoke("circle_apple_reconcile", 3000)


def _invoke(module, timeout, *args):
    result = subprocess.run([sys.executable, "-m", module, *args], timeout=timeout,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True)
    # Only the exact fixed-format status line is eligible for logging.
    final = result.stdout.strip().splitlines()[-1:] or [""]
    safe = re.fullmatch(
        r"circle_apple_(?:probe (?:Sandbox|Production) (?:verified_delivery|delivery_failed|"
        r"api_error|status_pending|invalid_response|configuration_error|verification_failed|deadline_exceeded)"
        r"|reconcile (?:Sandbox|Production) (?:check|apply) checked=\d+ written=\d+ failed=\d+)",
        final[0])
    report = log.info if safe and result.returncode == 0 else log.error
    report("%s", final[0] if safe else "circle_apple_job incomplete")


def _loop(stop, settings):
    import trust_voice_circle_apple_iap as iap
    while not stop.wait(60):
        try:
            _tick(iap, settings)
        except Exception:
            log.error("circle_apple_job unavailable")
        if settings[1] == "off":
            break


@asynccontextmanager
async def lifespan(app):
    stop = threading.Event()
    try:
        settings = _settings()
        if settings:
            threading.Thread(target=_loop, args=(stop,settings), daemon=True,
                             name="circle-apple-jobs").start()
    except Exception:
        log.error("circle_apple_job invalid_configuration")
    try:
        yield
    finally:
        stop.set()
