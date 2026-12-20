"""One-shot synthetic edge-to-private-scanner validation; no production files.

Only the explicitly named Render staging gateway can run the hosted checks.
A bounded background thread calls its own verified public HTTPS edge.
No credentials, response bodies or file bytes are logged.
"""
import asyncio
import os
import time
import threading
from urllib.parse import urlsplit

import httpx
import uvicorn
from fastapi import HTTPException

from upload_scanner.staging_runtime import BENIGN, EICAR, fixture_archive
from upload_scanner.staging_gateway import configured
from upload_scan_gate import FLOWS, require_bytes_scan

EXPECTED = "verifyd-upload-scanner-gateway-staging"
MAX_SECONDS = 480

def public_origin():
    origin = os.environ.get("RENDER_EXTERNAL_URL", "").rstrip("/")
    p = urlsplit(origin)
    host = os.environ.get("RENDER_EXTERNAL_HOSTNAME", "")
    if (os.environ.get("RENDER_SERVICE_NAME") != EXPECTED or p.scheme != "https"
            or p.hostname != host or not host.startswith(EXPECTED)
            or not host.endswith(".onrender.com") or p.path or p.query or p.fragment
            or p.port is not None or p.username is not None or p.password is not None):
        raise RuntimeError("Not the designated synthetic Render gateway")
    return origin

async def run_checks():
    origin = public_origin()
    _, token, _, _ = configured()
    deadline = time.monotonic() + MAX_SECONDS
    async with httpx.AsyncClient(verify=True, trust_env=False, follow_redirects=False,
                                  timeout=httpx.Timeout(20, connect=5)) as client:
        edge_deadline = min(deadline, time.monotonic() + 90)
        while time.monotonic() < edge_deadline:
            # Bounded retry because Render edge is routed only after readiness.
            try:
                r = await client.get(origin + "/health")
                if r.status_code == 200 and r.json().get("status") == "alive":
                    break
            except (httpx.HTTPError, ValueError):
                pass
            await asyncio.sleep(3)
        else:
            raise RuntimeError("Public staging TLS health unavailable")
        print("PASS: hosted gateway public HTTPS edge with verified certificate", flush=True)
        headers = {"Content-Type": "application/octet-stream", "Authorization": "Bearer unauthorized-test"}
        r = await client.post(origin + "/v1/scan", content=BENIGN, headers=headers)
        assert r.status_code == 401
        headers["Authorization"] = "Bearer " + token
        r = await client.post(origin + "/v1/scan", content=b"unapproved synthetic fixture", headers=headers)
        assert r.status_code == 503
        r = await client.post(origin + "/v1/scan", content=BENIGN, headers={**headers,"Content-Type":"text/plain"})
        assert r.status_code == 415
        r = await client.get(origin + "/v1/scan")
        assert r.status_code == 405
        r = await client.post(origin + "/v1/scan", content=b"x"*1024, headers=headers)
        assert r.status_code == 503
        print("PASS: hosted wrong token, unapproved fixture, content type, method and size rejected", flush=True)

    os.environ["VERIFYD_UPLOAD_SCANNER_ORIGIN"] = origin
    os.environ["VERIFYD_UPLOAD_SCANNER_TOKEN"] = token
    for flow in FLOWS:
        os.environ["VERIFYD_UPLOAD_SCAN_" + flow] = "0"
    for flow in sorted(FLOWS):
        if time.monotonic() >= deadline:
            raise RuntimeError("Hosted smoke deadline reached")
        switch = "VERIFYD_UPLOAD_SCAN_" + flow
        assert await require_bytes_scan(flow, BENIGN) is False
        os.environ[switch] = "1"
        try:
            assert await require_bytes_scan(flow, BENIGN) is True
            try:
                await require_bytes_scan(flow, EICAR)
            except HTTPException as exc:
                assert exc.status_code == 422
                assert exc.detail["error"] == "upload_scan_blocked"
            else:
                raise AssertionError("Detection did not block admission")
            print("PASS: staged admission " + flow + " disabled/no-op, benign accepted, test signature blocked", flush=True)
        finally:
            os.environ[switch] = "0"
    flow = "DOCS_BULK"
    os.environ["VERIFYD_UPLOAD_SCAN_" + flow] = "1"
    try:
        try:
            await require_bytes_scan(flow, fixture_archive())
        except HTTPException as exc:
            assert exc.status_code == 422
        else:
            raise AssertionError("Archive test signature not blocked")
        print("PASS: staged archive signature blocked by actual admission client", flush=True)
        os.environ["VERIFYD_UPLOAD_SCANNER_TOKEN"] = "intentionally-invalid-staging-token-0000"
        try:
            await require_bytes_scan(flow, BENIGN)
        except HTTPException as exc:
            assert exc.status_code == 503
        else:
            raise AssertionError("Unavailable scanner was not blocked")
        print("PASS: staged admission fails closed on rejected upstream credentials", flush=True)
    finally:
        os.environ["VERIFYD_UPLOAD_SCAN_" + flow] = "0"
        os.environ.pop("VERIFYD_UPLOAD_SCANNER_TOKEN", None)
        os.environ.pop("VERIFYD_UPLOAD_SCANNER_ORIGIN", None)
    print("VERIFYD_HOSTED_STAGING_GATEWAY_PASS all 14 flow switches; public TLS and pinned private TLS; synthetic only", flush=True)

def probe():
    try:
        asyncio.run(asyncio.wait_for(run_checks(), timeout=MAX_SECONDS))
    except Exception as exc:
        # Exception class alone, never print token, payload, URLs or server responses.
        print("VERIFYD_HOSTED_STAGING_GATEWAY_FAIL " + type(exc).__name__, flush=True)

if __name__ == "__main__":
    if os.environ.get("UPLOAD_STAGING_RUN_HOSTED_SMOKE") == "1":
        public_origin()
        configured()
        threading.Thread(target=probe, daemon=True).start()
    uvicorn.run("upload_scanner.staging_gateway:app", host="0.0.0.0",
                port=int(os.getenv("PORT", "10000")), workers=1,
                limit_concurrency=4, access_log=False)
