"""One Apple TEST notification, with no purchase or database operations.

Use a standalone Linux process: python circle_apple_probe.py --send-test
Set VERIFYD_CIRCLE_APPLE_RECONCILE_ENVIRONMENT to Sandbox or Production.
Reuse the reconciliation server key settings and the router's notification
and certificate settings. Production checkout can remain disabled.

Exit 0 means Apple reports successful delivery of a verified Circle TEST.
Exit 1 means delivery or verification was unsuccessful or inconclusive.
Exit 2 means setup failed. Do not automatically retry this command.
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import logging
import os
import re
import signal
import sys
import time

from circle_apple_reconcile import _client


class _Deadline(BaseException):
    """Stop even if an SDK operation catches Exception."""


def _expire(*_):
    raise _Deadline()


def _check(iap, verifier, env, payload, started):
    if not isinstance(payload, str) or not 0 < len(payload) <= 262144:
        raise ValueError("missing_payload")
    event = verifier.verify_and_decode_notification(payload)
    data = event.data
    if (event.notificationType != "TEST" or not event.notificationUUID
            or event.version != "2.0" or not data
            or iap._environment(data) != env or data.bundleId != iap.BUNDLE
            or (data.appAppleId != iap.APPLE_APP_ID
                and not (env == "Sandbox" and data.appAppleId is None))
            or type(event.signedDate) is not int
            or not started - 300_000 <= event.signedDate <= time.time_ns() // 1_000_000 + 300_000):
        raise ValueError("wrong_notification")


def _probe(env):
    try:
        import trust_voice_circle_apple_iap as iap

        verifier = iap._build_verifier(env)
        client = _client(iap, env)
    except Exception:
        return 2, "configuration_error"

    try:
        started = time.time_ns() // 1_000_000
        token = client.request_test_notification().testNotificationToken
        # SDK interpolates this token directly into a single path segment.
        if (not isinstance(token, str) or token in (".", "..")
                or not re.fullmatch(r"[A-Za-z0-9._~=-]{1,8192}", token)):
            return 1, "invalid_response"
        for delay in (2, 4, 8, 16, 30):
            time.sleep(delay)
            try:
                status = client.get_test_notification_status(token)
            except Exception as exc:
                # Apple 4040008 can mean the result is not yet available.
                if (getattr(exc, "http_status_code", None) == 404
                        and getattr(exc, "raw_api_error", None) == 4040008):
                    continue
                raise
            if not status.sendAttempts:
                continue
            if not isinstance(status.sendAttempts, list) or len(status.sendAttempts) > 6:
                return 1, "invalid_response"
            try:
                _check(iap, verifier, env, status.signedPayload, started)
            except Exception:
                return 1, "verification_failed"
            if any(a.sendAttemptResult == "SUCCESS" for a in status.sendAttempts):
                return 0, "verified_delivery"
            return 1, "delivery_failed"
        return 1, "status_pending"
    except Exception:
        return 1, "api_error"


def main(args):
    env = os.getenv("VERIFYD_CIRCLE_APPLE_RECONCILE_ENVIRONMENT")
    if args != ["--send-test"] or env not in ("Sandbox", "Production"):
        print("circle_apple_probe invalid_configuration")
        return 2
    # Standalone process only. Bound all network calls, including OCSP.
    # Keep SDK tracebacks, HTTP paths, and application startup logs private.
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            old = signal.signal(signal.SIGALRM, _expire)
            try:
                signal.alarm(120)
                code, result = _probe(env)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old)
    except _Deadline:
        code, result = 1, "deadline_exceeded"
    except Exception:
        code, result = 2, "configuration_error"
    finally:
        logging.disable(previous)
    print(f"circle_apple_probe {env} {result}")
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
