"""Private, bounded ClamAV scanning endpoint.

Deploy independently from application containers. No database or R2 credentials,
no user filenames, no external analysis API, and no automatic file release.
A no_detection result is only a point-in-time scan result, not a safety guarantee.
"""
import asyncio
import hashlib
import hmac
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

MAX_BYTES = 32 * 1024 * 1024
READ_TIMEOUT_SECONDS = 30
SCAN_TIMEOUT_SECONDS = 120
MIN_TOKEN_LENGTH = 32
NETWORK_GUARD = str(Path(__file__).with_name("scan_network_guard.py"))


def scan_file(path):
    return _scan_file(path, "32M", "128M", SCAN_TIMEOUT_SECONDS)


def scan_file_large(path):
    """Experimental private worker only; HTTP admission remains 32 MiB."""
    try:
        if not 0 < path.stat().st_size <= 500 * 1024 * 1024:
            return "inconclusive"
    except OSError:
        return "inconclusive"
    return _scan_file(path, "512M", "1024M", 240)


def _scan_file(path, max_file, max_scan, timeout):
    # Alert on encrypted containers and certain scan-limit conditions, instead
    # of treating them as harmless. Never ask ClamAV to execute/move files.
    cmd = [
        sys.executable, "-I", NETWORK_GUARD, "--no-summary", "--alert-encrypted=yes",
        "--alert-exceeds-max=yes", "--fail-if-cvd-older-than=2",
        "--max-filesize="+max_file, "--max-scansize="+max_scan,
        "--max-files=1000", "--max-recursion=8",
        "--follow-file-symlinks=0", "--follow-dir-symlinks=0",
        str(path),
    ]
    try:
        result = subprocess.run(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=timeout,
            check=False, cwd=str(path.parent),
            env={"PATH": "/usr/bin:/bin", "HOME": str(path.parent),
                 "TMPDIR": str(path.parent), "LANG": "C"},
        )
    except (OSError, subprocess.TimeoutExpired):
        return "inconclusive"
    if result.returncode == 0:
        return "no_detection"
    if result.returncode == 1:
        return "blocked"
    return "inconclusive"


def response(status, code, **fields):
    return JSONResponse({"status": status, **fields}, status_code=code,
                        headers={"Cache-Control": "no-store"})


def create_app(*, token=None, scanner=scan_file):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lock = asyncio.Lock()

    @app.get("/health")
    async def health():
        # Liveness only. Does not assert signature readiness or scan success.
        return response("alive", 200)

    @app.post("/v1/scan")
    async def scan(request: Request):
        secret = token if token is not None else os.getenv("UPLOAD_SCANNER_TOKEN", "")
        if not isinstance(secret, str) or len(secret) < MIN_TOKEN_LENGTH:
            return response("unavailable", 503)
        auth = request.headers.get("authorization", "")
        if not hmac.compare_digest(auth.encode("utf-8"), ("Bearer " + secret).encode("utf-8")):
            return response("unauthorized", 401)
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/octet-stream":
            return response("unsupported_content_type", 415)
        lengths = request.headers.getlist("content-length")
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit() or len(lengths[0]) > 10:
            return response("length_required", 411)
        count = int(lengths[0])
        if not 0 < count <= MAX_BYTES:
            return response("size_limit", 413)
        # Never queue unbounded concurrent file bodies in memory or on disk.
        if lock.locked():
            return response("busy", 503)
        await lock.acquire()
        try:
            with tempfile.TemporaryDirectory(prefix="verifyd-scan-") as directory:
                path = Path(directory) / "sample"
                digest = hashlib.sha256()
                seen = 0
                try:
                    async def receive():
                        nonlocal seen
                        with path.open("xb") as out:
                            async for chunk in request.stream():
                                seen += len(chunk)
                                if seen > count or seen > MAX_BYTES:
                                    return False
                                out.write(chunk)
                                digest.update(chunk)
                        return seen == count
                    valid = await asyncio.wait_for(receive(), timeout=READ_TIMEOUT_SECONDS)
                    if not valid:
                        return response("invalid_length", 400)
                except (OSError, asyncio.TimeoutError):
                    return response("inconclusive", 503)
                except Exception:
                    return response("invalid_upload", 400)
                try:
                    verdict = await run_in_threadpool(scanner, path)
                except Exception:
                    verdict = "inconclusive"
                if verdict not in ("no_detection", "blocked"):
                    verdict = "inconclusive"
                return response(verdict, 503 if verdict == "inconclusive" else 200,
                                sha256=digest.hexdigest(), byte_size=seen)
        finally:
            lock.release()

    return app


app = create_app()


