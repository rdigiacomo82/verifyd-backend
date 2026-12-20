"""Verify only the synthetic-only staging HTTPS scanner, never a production API."""
import hashlib
import os
from urllib.parse import urlsplit
import httpx
from upload_scanner.staging_runtime import BENIGN, EICAR, fixture_archive

def main():
    origin = os.environ["VERIFYD_SYNTHETIC_SCANNER_ORIGIN"].rstrip("/")
    token = os.environ["VERIFYD_SYNTHETIC_SCANNER_TOKEN"]
    p = urlsplit(origin)
    if (p.scheme != "https" or not p.hostname or p.username is not None or p.password is not None
            or p.path or p.query or p.fragment or len(token) < 32):
        raise SystemExit("Expected isolated scanner HTTPS origin and dedicated test token")
    headers = {"Authorization": "Bearer " + token, "Content-Type": "application/octet-stream",
               "Accept": "application/json", "Accept-Encoding": "identity"}
    with httpx.Client(verify=True, trust_env=False, follow_redirects=False,
                      timeout=httpx.Timeout(155, connect=10)) as client:
        url = origin + "/v1/scan"
        denied = client.post(url, content=BENIGN, headers={**headers, "Authorization": "Bearer invalid-staging-token"})
        assert denied.status_code in (401, 403), "Unauthenticated upload was not denied"
        for payload, verdict in ((BENIGN, "no_detection"), (EICAR, "blocked"), (fixture_archive(), "blocked")):
            with client.stream("POST", url, content=payload, headers=headers) as response:
                assert response.status_code == 200, f"Unexpected HTTP status {response.status_code}"
                data = bytearray()
                for chunk in response.iter_bytes():
                    data.extend(chunk)
                    assert len(data) <= 4096, "Response too large"
                import json
                result = json.loads(data)
                assert result["status"] == verdict
                assert result["sha256"] == hashlib.sha256(payload).hexdigest()
                assert result["byte_size"] == len(payload)
        unknown = client.post(url, content=b"unknown synthetic test fixture", headers=headers)
        assert unknown.status_code == 503, "Staging accepted an unreviewed sample"
    print("PASS: isolated HTTPS scanner verified authorization, all three fixed verdicts, digest binding and unknown-fixture denial.")

if __name__ == "__main__":
    main()
