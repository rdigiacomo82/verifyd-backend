"""Run from the synthetic staging scanner only (loopback or its own TLS hostname).
No token, file bytes, account data or full response bodies are printed.
"""
import hashlib
import json
import os
import ssl
from pathlib import Path
import time
import urllib.error
import urllib.request
from upload_scanner.staging_runtime import BENIGN, EICAR, fixture_archive

def main():
    token = os.environ["UPLOAD_SCANNER_TOKEN"]
    assert len(token) >= 32
    port = int(os.environ.get("PORT", "10000"))
    cert = os.environ.get("UPLOAD_SCANNER_TLS_CERT_FILE", "")
    hostname = os.environ.get("UPLOAD_STAGING_TLS_HOSTNAME", "")
    if hostname and not cert:
        deadline = time.monotonic() + 420
        while time.monotonic() < deadline:
            candidates = list(Path("/tmp").glob("verifyd-staging-tls-*/cert.pem"))
            if len(candidates) == 1 and "END CERTIFICATE" in candidates[0].read_text():
                cert = str(candidates[0])
                break
            time.sleep(2)
        if not cert:
            raise RuntimeError("Expected a single staging public certificate")
    if cert:
        # The self-probe validates the same certificate and hostname as a peer.
        assert hostname, "TLS test hostname is required"
        origin = f"https://{hostname}:{port}"
        context = ssl.create_default_context(cafile=cert)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context))
    else:
        origin = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path, payload=None, key=None):
        headers = {"Content-Type": "application/octet-stream"}
        if key is not None:
            headers["Authorization"] = "Bearer " + key
        req = urllib.request.Request(origin + path, data=payload, headers=headers)
        try:
            with opener.open(req, timeout=145 if payload else 3) as res:
                return res.status, json.load(res)
        except urllib.error.HTTPError as exc:
            return exc.code, json.load(exc)
    deadline = time.monotonic() + 420
    while time.monotonic() < deadline:
        try:
            if request("/health")[0] == 200:
                break
        except (OSError, ValueError):
            pass
        time.sleep(3)
    else:
        raise RuntimeError("Staging scanner is not ready")
    assert request("/v1/scan", BENIGN)[0] == 401
    assert request("/v1/scan", BENIGN, "not-the-token")[0] == 401
    print("PASS: unauthorized requests are rejected", flush=True)
    for sample, expected, label in ((BENIGN,"no_detection","benign text"),
                                     (EICAR,"blocked","harmless antivirus test signature"),
                                     (fixture_archive(),"blocked","archive test signature")):
        code, result = request("/v1/scan", sample, token)
        assert code == 200 and result.get("status") == expected, label
        assert result.get("sha256") == hashlib.sha256(sample).hexdigest(), label
        assert result.get("byte_size") == len(sample), label
        print("PASS: " + label + " exact verdict, hash and size", flush=True)
    code, result = request("/v1/scan", b"unapproved synthetic input", token)
    assert code == 503 and result.get("status") == "inconclusive"
    print("PASS: unapproved staging file rejected", flush=True)
    print("PASS: all five staging " + ("verified HTTPS" if cert else "HTTP") + " contract checks", flush=True)

if __name__ == "__main__":
    main()
