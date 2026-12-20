"""Opt-in, fail-closed pre-release scan admission for bounded new uploads.

No transport or file I/O occurs when a flow is disabled. This is not an ACL,
parser sandbox, or retrospective scan. Keep every existing authorization check.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import ssl
import stat
import threading
from urllib.parse import urlsplit

from fastapi import HTTPException

MAX_BYTES = 32 * 1024 * 1024
MAX_RESPONSE = 4096
TOTAL_TIMEOUT_SECONDS = 155
# Bound in-flight upload copies and network requests per API process. The
# isolated scanner additionally enforces its own single-request limit.
_BUSY = threading.BoundedSemaphore(1)
LOG = logging.getLogger(__name__)
FLOWS = frozenset({
    "CIRCLE_ATTACHMENT", "CIRCLE_EMAIL", "PROFILE_MEDIA", "VOICEMAIL_GREETING",
    "CLASSROOM_QUARANTINE", "SAFETY_ROSTER_DOCUMENT", "VIDEO", "PHOTO", "AUDIO",
    "DOCS_BULK", "TRUST_MAIL", "DOCUMENT", "WIDGET_VIDEO", "VERIFY_SEAL", "LEGACY_R2_AUDIT",
})


def enabled(flow: str) -> bool:
    if flow not in FLOWS:
        raise ValueError("Unknown upload scan flow")
    raw = os.getenv(f"VERIFYD_UPLOAD_SCAN_{flow}", "0").strip()
    if raw not in {"0", "1"}:
        raise _error("upload_scan_configuration_invalid", 503)
    return raw == "1"


def _error(code: str, status: int) -> HTTPException:
    messages = {
        "upload_scan_size_limit": "This file exceeds the current isolated scan limit.",
        "upload_scan_blocked": "This file did not pass the security inspection. It was not accepted.",
        "upload_scan_unavailable": "Security inspection is temporarily unavailable. Please retry later.",
        "upload_scan_configuration_invalid": "Security inspection is temporarily unavailable.",
    }
    return HTTPException(status_code=status, detail={"error": code, "message": messages[code]})


def _config():
    base = os.getenv("VERIFYD_UPLOAD_SCANNER_ORIGIN", "").strip()
    token = os.getenv("VERIFYD_UPLOAD_SCANNER_TOKEN", "")
    origin = urlsplit(base)
    # Only a deployment-configured HTTPS origin. Never use a request-provided
    # URL, follow redirects, or honor environment proxies. No default endpoint.
    if (origin.scheme != "https" or not origin.hostname or origin.username is not None
            or origin.password is not None or origin.path not in ("", "/")
            or origin.query or origin.fragment or len(token) < 32
            or not token.isascii() or any(c.isspace() for c in token)):
        raise _error("upload_scan_configuration_invalid", 503)
    _ = origin.port  # raises for malformed port
    ca = os.getenv("VERIFYD_UPLOAD_SCANNER_CA_FILE", "").strip()
    context = ssl.create_default_context(cafile=ca or None)
    return base.rstrip("/") + "/v1/scan", token, context


async def _remote(payload: bytes):
    # The disabled path must not require or import the optional transport.
    mode = os.getenv("VERIFYD_UPLOAD_SCANNER_TRANSPORT", "https").strip()
    if mode == "r2_validation":
        from upload_scanner.quarantine_gate_transport import scan_payload
        return await asyncio.to_thread(scan_payload, payload)
    if mode != "https":
        raise _error("upload_scan_configuration_invalid", 503)
    import httpx
    url, token, context = _config()
    headers = {"Authorization": "Bearer " + token, "Content-Type": "application/octet-stream",
               "Accept": "application/json", "Accept-Encoding": "identity"}
    async with httpx.AsyncClient(verify=context, trust_env=False, follow_redirects=False,
                                 timeout=httpx.Timeout(145.0, connect=5.0, write=30.0, pool=2.0)) as client:
        async with client.stream("POST", url, content=payload, headers=headers) as response:
            if response.status_code != 200 or response.headers.get("content-encoding", "identity") != "identity":
                raise _error("upload_scan_unavailable", 503)
            raw = bytearray()
            async for block in response.aiter_raw(chunk_size=MAX_RESPONSE):
                raw.extend(block)
                if len(raw) > MAX_RESPONSE:
                    raise _error("upload_scan_unavailable", 503)
            return json.loads(raw)


def _check_size(size: int):
    if not 0 < size <= MAX_BYTES:
        raise _error("upload_scan_size_limit", 413)


async def _inspect(payload: bytes, flow: str):
    _check_size(len(payload))
    try:
        async with asyncio.timeout(TOTAL_TIMEOUT_SECONDS):
            if os.getenv("VERIFYD_UPLOAD_SCANNER_TRANSPORT", "https").strip() == "r2_production":
                from upload_scanner.quarantine_production_candidate import scan_for_flow
                verdict = await asyncio.to_thread(scan_for_flow, flow, payload)
            else:
                verdict = await _remote(payload)
        if (not isinstance(verdict, dict) or type(verdict.get("byte_size")) is not int
                or verdict["byte_size"] != len(payload)
                or verdict.get("sha256") != hashlib.sha256(payload).hexdigest()):
            raise _error("upload_scan_unavailable", 503)
        if verdict.get("status") == "blocked":
            raise _error("upload_scan_blocked", 422)
        if verdict.get("status") != "no_detection":
            raise _error("upload_scan_unavailable", 503)
    except HTTPException:
        raise
    except Exception:
        # Never log URLs, tokens, response bodies, file names or contents.
        LOG.warning("Upload security inspection unavailable flow=%s", flow)
        raise _error("upload_scan_unavailable", 503) from None


async def require_bytes_scan(flow: str, payload: bytes) -> bool:
    if not enabled(flow):
        return False
    if type(payload) is not bytes:
        raise _error("upload_scan_unavailable", 503)
    _check_size(len(payload))
    if not _BUSY.acquire(blocking=False):
        raise _error("upload_scan_unavailable", 503)
    try:
        await _inspect(payload, flow)
        return True
    finally:
        _BUSY.release()


def _read_private(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077
                or info.st_uid != os.geteuid() or info.st_nlink != 1):
            raise _error("upload_scan_unavailable", 503)
        _check_size(info.st_size)
        payload = file.read(MAX_BYTES + 1)
        if len(payload) != info.st_size:
            raise _error("upload_scan_unavailable", 503)
        return payload


async def require_path_scan(flow: str, path, *, discard_on_error=False) -> bool:
    """Inspect owner-only, application-generated staging files before parsing.

    Recheck the bytes after scanning. Callers must keep the path private and
    exclusive until they consume it. Never accept a user-provided filesystem path.
    """
    acquired = False
    try:
        if not enabled(flow):
            if os.getenv("VERIFYD_UPLOAD_SCAN_EXTENDED_PATHS","0") == "1":
                from upload_scanner.extended_path_gate import selected, require
                if selected(flow):
                    return await asyncio.to_thread(require, flow, path)
            return False
        if not _BUSY.acquire(blocking=False):
            raise _error("upload_scan_unavailable", 503)
        acquired = True
        payload = await asyncio.to_thread(_read_private, path)
        await _inspect(payload, flow)
        current = await asyncio.to_thread(_read_private, path)
        if hashlib.sha256(current).digest() != hashlib.sha256(payload).digest():
            raise _error("upload_scan_unavailable", 503)
        return True
    except BaseException as exc:
        if discard_on_error:
            try:
                os.unlink(path)
            except OSError:
                pass
        if isinstance(exc, (HTTPException, asyncio.CancelledError)):
            raise
        if not isinstance(exc, Exception):
            raise
        raise _error("upload_scan_unavailable", 503) from None
    finally:
        if acquired:
            _BUSY.release()
