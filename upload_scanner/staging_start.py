"""Staging-only bootstrap. Never accepts production uploads."""
import os
import base64
import re
import subprocess
from pathlib import Path
import tempfile
import threading
import uvicorn

from upload_scanner.start import refresh, refresh_loop
from upload_scanner.staging_runtime import BENIGN, EICAR, synthetic_scan

def ephemeral_tls(hostname):
    # Staging fixture service only. The synthetic gateway explicitly pins
    # a fresh self-signed leaf; restart or expiry requires re-pinning.
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?", hostname):
        raise SystemExit("Invalid synthetic TLS hostname.")
    folder = Path(tempfile.mkdtemp(prefix="verifyd-staging-tls-"))
    cert, key = folder / "cert.pem", folder / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                    "-sha256", "-days", "2", "-subj", "/CN=" + hostname,
                    "-addext", "subjectAltName=DNS:" + hostname,
                    "-addext", "basicConstraints=critical,CA:FALSE",
                    "-addext", "extendedKeyUsage=serverAuth",
                    "-keyout", str(key), "-out", str(cert)],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=30, check=True)
    key.chmod(0o600)
    # Only the public leaf is emitted so the isolated test peer can pin it.
    print("VERIFYD_STAGING_PUBLIC_CERT_BASE64=" + base64.b64encode(cert.read_bytes()).decode("ascii"), flush=True)
    return str(cert), str(key)

def main():
    token = os.getenv("UPLOAD_SCANNER_TOKEN", "")
    if len(token) < 32 or not token.isascii() or any(x.isspace() for x in token):
        raise SystemExit("Dedicated staging authentication required.")
    if not refresh():
        raise SystemExit("Initial ClamAV definitions refresh failed.")
    with tempfile.TemporaryDirectory(prefix="verifyd-scanner-startup-") as d:
        sample = Path(d) / "fixture"
        sample.write_bytes(BENIGN)
        if synthetic_scan(sample) != "no_detection":
            raise SystemExit("Benign readiness scan failed.")
        sample.write_bytes(EICAR)
        if synthetic_scan(sample) != "blocked":
            raise SystemExit("Detection readiness scan failed.")
    # If a Render HTTPS gateway is used, TLS terminates there. The scanner
    # container can instead terminate TLS using private, mounted PEM files.
    cert = os.getenv("UPLOAD_SCANNER_TLS_CERT_FILE", "").strip()
    key = os.getenv("UPLOAD_SCANNER_TLS_KEY_FILE", "").strip()
    hostname = os.getenv("UPLOAD_STAGING_TLS_HOSTNAME", "").strip()
    if hostname and not cert and not key:
        cert, key = ephemeral_tls(hostname)
    if bool(cert) != bool(key):
        raise SystemExit("Incomplete scanner TLS configuration.")
    threading.Thread(target=refresh_loop, daemon=True).start()
    uvicorn.run("upload_scanner.staging_runtime:app", host="0.0.0.0",
                port=int(os.getenv("PORT", "10000")), workers=1,
                limit_concurrency=4, timeout_keep_alive=5, access_log=False,
                ssl_certfile=cert or None, ssl_keyfile=key or None)

if __name__ == "__main__":
    main()
