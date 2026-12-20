"""Synthetic-only HTTPS ingress gateway to the isolated scanner.

No public ClamAV service, application credentials or arbitrary upstream paths.
Deploy as a separate staging web service with platform HTTPS termination;
its only upstream is the independently provisioned private TLS scanner.
"""
from __future__ import annotations
import asyncio
import base64
import hashlib
import hmac
import json
import os
import ssl
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from upload_scanner.staging_runtime import FIXTURES, MAX_FIXTURE_SIZE

MAX_REPLY = 4096

def reply(status, code, **fields):
    return JSONResponse({"status": status, **fields}, status_code=code,
                        headers={"Cache-Control": "no-store"})

def configured():
    origin = os.environ.get("UPLOAD_STAGING_PRIVATE_SCANNER_ORIGIN", "").strip()
    public_token = os.environ.get("UPLOAD_STAGING_GATEWAY_TOKEN", "")
    upstream_token = os.environ.get("UPLOAD_STAGING_PRIVATE_SCANNER_TOKEN", "")
    ca = os.environ.get("UPLOAD_STAGING_PRIVATE_SCANNER_CA_FILE", "").strip()
    public_leaf = os.environ.get("UPLOAD_STAGING_PRIVATE_SCANNER_PUBLIC_CERT_BASE64", "").strip()
    url = urlsplit(origin)
    if (url.scheme != "https" or not url.hostname or url.username is not None
            or url.password is not None or url.path not in ("", "/") or url.query or url.fragment
            or bool(ca) == bool(public_leaf) or public_token == upstream_token
            or any(len(s) < 32 or not s.isascii() or any(c.isspace() for c in s)
                   for s in (public_token, upstream_token))):
        raise ValueError("Incomplete isolated staging configuration")
    _ = url.port
    if public_leaf:
        if len(public_leaf) > 8192:
            raise ValueError("Invalid synthetic certificate")
        context = ssl.create_default_context(cadata=base64.b64decode(public_leaf, validate=True).decode("ascii"))
    else:
        context = ssl.create_default_context(cafile=ca)
    return origin.rstrip("/") + "/v1/scan", public_token, upstream_token, context

def app_for(*, configuration=configured, transport=None):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lock = asyncio.Lock()

    @app.get("/health")
    async def health():
        return reply("alive", 200)

    @app.post("/v1/scan")
    async def scan(request: Request):
        try:
            url, key, upstream_key, context = configuration()
        except Exception:
            return reply("unavailable", 503)
        if not hmac.compare_digest(request.headers.get("authorization", "").encode(), ("Bearer " + key).encode()):
            return reply("unauthorized", 401)
        if request.headers.get("content-type", "").split(";",1)[0].strip().lower() != "application/octet-stream":
            return reply("unsupported_content_type", 415)
        lengths = request.headers.getlist("content-length")
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit() or len(lengths[0]) > 10:
            return reply("length_required", 411)
        size = int(lengths[0])
        if not 0 < size <= MAX_FIXTURE_SIZE:
            return reply("inconclusive", 503)
        if lock.locked():
            return reply("busy", 503)
        await lock.acquire()
        try:
            async def receive():
                buf = bytearray()
                async for chunk in request.stream():
                    if len(buf) + len(chunk) > size:
                        raise ValueError("Length mismatch")
                    buf.extend(chunk)
                if len(buf) != size:
                    raise ValueError("Length mismatch")
                return bytes(buf)
            payload = await asyncio.wait_for(receive(), 10)
            digest = hashlib.sha256(payload).hexdigest()
            fixture = FIXTURES.get(digest)
            if fixture is None or not hmac.compare_digest(payload, fixture):
                return reply("inconclusive", 503)
            # Only a fixed approved sample can leave the gateway, and never
            # forward client identity, headers, filename or gateway token.
            headers = {"Authorization": "Bearer " + upstream_key,
                       "Content-Type": "application/octet-stream",
                       "Accept": "application/json", "Accept-Encoding": "identity"}
            async with asyncio.timeout(145):
                async with httpx.AsyncClient(verify=context, trust_env=False,
                                              follow_redirects=False, transport=transport,
                                              timeout=httpx.Timeout(140, connect=5)) as client:
                    async with client.stream("POST", url, content=payload, headers=headers) as response:
                        if response.status_code != 200 or response.headers.get("content-encoding","identity") != "identity":
                            return reply("inconclusive", 503)
                        raw = bytearray()
                        async for chunk in response.aiter_raw(chunk_size=MAX_REPLY):
                            raw.extend(chunk)
                            if len(raw) > MAX_REPLY:
                                return reply("inconclusive", 503)
            result = json.loads(raw)
            if (not isinstance(result, dict) or result.get("sha256") != digest
                    or type(result.get("byte_size")) is not int or result["byte_size"] != size
                    or result.get("status") not in ("no_detection", "blocked")):
                return reply("inconclusive", 503)
            return reply(result["status"], 200, sha256=digest, byte_size=size)
        except Exception:
            return reply("inconclusive", 503)
        finally:
            lock.release()
    return app

app = app_for()
