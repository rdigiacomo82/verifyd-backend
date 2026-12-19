"""Synthetic-only real-engine check, run in a disposable CI runner."""
import hashlib
import io
import json
import secrets
import subprocess
import time
import urllib.error
import urllib.request
import zipfile


BASE = "http://127.0.0.1:10000"
NAME = "verifyd-scanner-ci"
TOKEN = secrets.token_urlsafe(48)


def request(path, payload=None, authorized=True):
    headers = {"Content-Type": "application/octet-stream"}
    if authorized:
        headers["Authorization"] = "Bearer " + TOKEN
    req = urllib.request.Request(BASE + path, data=payload,
                                 method="GET" if payload is None else "POST",
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=150 if payload is not None else 3) as res:
            return res.status, json.load(res)
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


def wait_ready():
    deadline = time.monotonic() + 420
    while time.monotonic() < deadline:
        try:
            status, data = request("/health", authorized=False)
            if status == 200 and data.get("status") == "alive":
                return
        except (OSError, ValueError):
            pass
        state = subprocess.check_output(
            ["docker", "inspect", "-f", "{{.State.Running}}", NAME],
            text=True,
        ).strip()
        if state != "true":
            # No production user content or auth is logged by the test scanner.
            subprocess.run(["docker", "logs", "--tail", "30", NAME], check=False)
            raise RuntimeError("Standalone scanner exited before readiness.")
        time.sleep(5)
    raise RuntimeError("Scanner did not become ready after refreshing signatures.")


def check(payload, expected):
    status, response = request("/v1/scan", payload)
    assert status == 200 and response.get("status") == expected, (
        f"Expected {expected}, got HTTP {status} {response.get('status')}"
    )
    assert response.get("sha256") == hashlib.sha256(payload).hexdigest()
    assert response.get("byte_size") == len(payload)


if __name__ == "__main__":
    # A generated test-only token, no production credentials or live network.
    # The CI container's only published port is loopback. The container needs
    # outbound access solely for the initial official signature refresh.
    import os
    env = {**os.environ, "UPLOAD_SCANNER_TOKEN": TOKEN}
    subprocess.run([
        "docker", "run", "-d", "--name", NAME,
        "--cap-drop=ALL", "--security-opt", "no-new-privileges:true",
        "--memory=3g", "--cpus=2", "--pids-limit=128",
        "-p", "127.0.0.1:10000:10000", "-e", "UPLOAD_SCANNER_TOKEN",
        "verifyd-scanner-ci",
    ], env=env, check=True, stdout=subprocess.DEVNULL)
    try:
        wait_ready()
        assert request("/v1/scan", b"synthetic test", authorized=False)[0] == 401
        check(b"VeriFYD synthetic ordinary practice material.", "no_detection")
        print("PASS: current antivirus definitions accept ordinary synthetic text")
        # EICAR is a standard harmless antivirus test signature, not malware.
        eicar = (b'X5O!P%@AP[4' + bytes([92]) +
                 b'PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*')
        assert len(eicar) == 68
        check(eicar, "blocked")
        print("PASS: actual engine blocks standard anti-malware test signature")
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as out:
            out.writestr("synthetic.test", eicar)
        check(archive.getvalue(), "blocked")
        print("PASS: actual engine detects test signature inside ZIP")
        from upload_scanner.ci_tls_gate import real_engine_checks
        real_engine_checks(TOKEN, b"VeriFYD synthetic ordinary practice material.", eicar, archive.getvalue())
        # Verify the deployment-only fixture admission in the same isolated
        # container with genuine definitions; no network or live customer data.
        deployment_probe = """from pathlib import Path
import tempfile
from upload_scanner.staging_runtime import BENIGN,EICAR,fixture_archive,synthetic_scan
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'fixture'
    for data,verdict in ((BENIGN,'no_detection'),(EICAR,'blocked'),(fixture_archive(),'blocked'),(b'unknown fixture','inconclusive')):
        p.write_bytes(data)
        assert synthetic_scan(p)==verdict, verdict
print('PASS: deployment-only profile refuses unknown files and detects approved synthetic signature fixtures under child network restrictions')
"""
        subprocess.run(["docker", "exec", NAME, "python", "-c", deployment_probe], check=True)
        leftover = subprocess.check_output(["docker", "exec", NAME, "find",
            "/tmp", "-maxdepth", "1", "-name", "verifyd-scan-*"],
            text=True).strip()
        assert not leftover, "Scanner retained temporary scan folders"
        print("PASS: temporary scan folders removed")
    finally:
        subprocess.run(["docker", "rm", "-f", NAME], stdout=subprocess.DEVNULL, check=False)

