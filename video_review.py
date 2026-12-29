"""Per-upload options and a short-lived HTTPS connection for sequential reviews."""
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import time
import urllib.error
import urllib.request

from video_cpu import tune_upload

log = logging.getLogger("verifyd.review")
_ENDPOINT = "https://api.openai.com/v1/chat/completions"


@dataclass(frozen=True)
class UploadReview:
    fast_audio: bool
    client: object = None
    pending: object = None


@contextmanager
def upload_review(*, pending=None):
    # Resolve RQ state on the job thread. The audio executor receives only
    # this job's options, never the parent queue or another job's connection.
    fast_audio = tune_upload("AUDIO")
    client = None
    if tune_upload("GPT"):
        try:
            import ssl
            import httpx
            # Keep the existing transport for installations using a proxy.
            proxies = urllib.request.getproxies()
            if not (proxies.get("https") or proxies.get("all")):
                client = httpx.Client(
                    verify=ssl.create_default_context(), trust_env=False,
                    follow_redirects=False,
                    limits=httpx.Limits(max_connections=1, max_keepalive_connections=1,
                                       keepalive_expiry=15.0),
                )
        except Exception:
            # No request has been made. The existing urllib transport is safe.
            log.warning("Video review connection pooling unavailable")
    try:
        yield UploadReview(fast_audio, client, pending)
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                log.warning("Video review connection close failed")


def read_review(req, *, timeout, review, stage):
    """One submission per call. The existing vision caller owns 429 backoff."""
    client = review.client if review is not None else None
    # Begin local work only when actually dispatching the final model.
    # No extra model calls. A retry cannot launch another encoder.
    pending = getattr(review, "pending", None)
    if stage == "full" and pending is not None:
        pending.start()
    started = time.monotonic()
    try:
        if client is None:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read()
        if req.full_url != _ENDPOINT or req.get_method() != "POST":
            raise ValueError("Unexpected review destination")
        # Reuse only the connection. Keep headers, images and prompts local
        # to the request, and never follow redirects or replay a failed POST.
        try:
            response = client.post(_ENDPOINT, headers=dict(req.header_items()),
                                   content=req.data, timeout=timeout)
        finally:
            client.cookies.clear()
        if not 200 <= response.status_code < 300:
            raise urllib.error.HTTPError(_ENDPOINT, response.status_code,
                                         "Review request unsuccessful", {}, None)
        return response.content
    finally:
        if review is not None:
            log.info("Video review request stage=%s pooled=%s duration_ms=%d",
                     stage, client is not None, 1000 * (time.monotonic() - started))
