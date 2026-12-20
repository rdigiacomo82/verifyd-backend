"""Disposable loopback TLS admission tests; never use production data or hosts."""
import asyncio
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
import os
from pathlib import Path
import secrets
import ssl
import subprocess
import tempfile
import threading
from unittest.mock import patch
from fastapi import HTTPException
import upload_scan_gate as gate

FILE_FLOWS = {"CIRCLE_ATTACHMENT", "VIDEO", "PHOTO", "AUDIO", "DOCUMENT",
              "DOCS_BULK", "TRUST_MAIL", "WIDGET_VIDEO", "VERIFY_SEAL"}
GOOD = b"VeriFYD synthetic practice upload."
# Not malware; merely a marker understood only by the simulated test responder.
BLOCKED = b"synthetic-rejected-marker"

@contextmanager
def tls_server(responder):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        cert, key = root / "cert.pem", root / "key.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                        "-days", "1", "-subj", "/CN=localhost",
                        "-addext", "subjectAltName=IP:127.0.0.1",
                        "-addext", "basicConstraints=critical,CA:TRUE",
                        "-keyout", str(key), "-out", str(cert)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if self.path != "/v1/scan" or not 0 < length <= 1024 * 1024:
                    self.send_error(400)
                    return
                payload = self.rfile.read(length)
                status, data = responder(payload, self.headers.get("Authorization", ""))
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(cert, key)
        server.socket = tls.wrap_socket(server.socket, server_side=True)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield root, "https://127.0.0.1:" + str(server.server_port), str(cert)
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)

async def decision(flow, data, root, expected):
    path = root / "private-staging"
    use_path = flow in FILE_FLOWS
    if use_path:
        path.write_bytes(data)
        path.chmod(0o600)
    try:
        scanned = (await gate.require_path_scan(flow, path, discard_on_error=True)
                   if use_path else await gate.require_bytes_scan(flow, data))
    except HTTPException as exc:
        assert exc.status_code == expected, (flow, exc.status_code, expected)
        if use_path:
            assert not path.exists(), "Rejected temporary file retained"
    else:
        assert expected == 200 and scanned is True, (flow, expected)
        if use_path:
            assert path.read_bytes() == data
    finally:
        if path.exists():
            path.unlink()

async def synthetic_checks():
    token = secrets.token_urlsafe(48)
    behavior = {"mode": "normal"}
    calls = []
    def respond(data, auth):
        calls.append(data)
        if auth != "Bearer " + token:
            return 401, {}
        if behavior["mode"] == "offline":
            return 503, {}
        if behavior["mode"] == "redirect":
            return 302, {}
        result = {"status": "blocked" if data == BLOCKED else "no_detection",
                  "byte_size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        if behavior["mode"] == "mismatch":
            result["sha256"] = "0" * 64
        return 200, result

    with tls_server(respond) as (root, origin, cert):
        config = {"VERIFYD_UPLOAD_SCANNER_ORIGIN": origin,
                  "VERIFYD_UPLOAD_SCANNER_TOKEN": token,
                  "VERIFYD_UPLOAD_SCANNER_CA_FILE": cert}
        with patch.dict(os.environ, config, clear=True):
            for flow in sorted(gate.FLOWS):
                with patch.dict(os.environ, {"VERIFYD_UPLOAD_SCAN_" + flow: "1"}):
                    await decision(flow, GOOD, root, 200)
                    await decision(flow, BLOCKED, root, 422)
            assert len(calls) == 2 * len(gate.FLOWS)
            print("PASS: all 14 flow gates accept or reject via actual verified loopback TLS")
            with patch.dict(os.environ, {"VERIFYD_UPLOAD_SCAN_VIDEO": "1"}):
                for failure in ("offline", "redirect", "mismatch"):
                    behavior["mode"] = failure
                    await decision("VIDEO", GOOD, root, 503)
                behavior["mode"] = "normal"
                with patch.dict(os.environ, {"VERIFYD_UPLOAD_SCANNER_TOKEN": secrets.token_urlsafe(48)}):
                    await decision("VIDEO", GOOD, root, 503)
                before = len(calls)
                with patch.dict(os.environ, {"VERIFYD_UPLOAD_SCANNER_CA_FILE": ""}):
                    await decision("VIDEO", GOOD, root, 503)
                assert len(calls) == before
                print("PASS: outage, redirect, wrong digest, wrong token and untrusted certificate fail closed")
            before = len(calls)
            assert not await gate.require_bytes_scan("PROFILE_MEDIA", GOOD)
            assert len(calls) == before
            print("PASS: disabled flow makes no remote request")

def real_engine_checks(token, good, eicar, archive):
    """Call only while the isolated CI container is running on loopback."""
    def respond(data, auth):
        conn = http.client.HTTPConnection("127.0.0.1", 10000, timeout=150)
        try:
            conn.request("POST", "/v1/scan", body=data,
                         headers={"Authorization": auth, "Content-Type": "application/octet-stream"})
            res = conn.getresponse()
            return res.status, json.loads(res.read(4096))
        finally:
            conn.close()

    async def checks():
        with tls_server(respond) as (root, origin, cert):
            config = {"VERIFYD_UPLOAD_SCANNER_ORIGIN": origin,
                      "VERIFYD_UPLOAD_SCANNER_TOKEN": token,
                      "VERIFYD_UPLOAD_SCANNER_CA_FILE": cert,
                      "VERIFYD_UPLOAD_SCAN_PROFILE_MEDIA": "1",
                      "VERIFYD_UPLOAD_SCAN_VIDEO": "1"}
            with patch.dict(os.environ, config, clear=True):
                await decision("PROFILE_MEDIA", good, root, 200)
                await decision("PROFILE_MEDIA", eicar, root, 422)
                await decision("VIDEO", archive, root, 422)
                print("PASS: real scanner through verified TLS accepts benign bytes and refuses harmless test signature in raw and archive uploads")
    asyncio.run(checks())

if __name__ == "__main__":
    asyncio.run(synthetic_checks())
