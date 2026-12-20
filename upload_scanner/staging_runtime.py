"""Synthetic-only scanner for isolated deployment verification.

Never configure a live API to use this staging service. It refuses any body
except the reviewed harmless fixtures; the ordinary scanner code is unchanged
outside the dedicated scanner container.
"""
import hashlib
import io
import secrets
import zipfile
from pathlib import Path
from upload_scanner.service import create_app, scan_file

BENIGN = b"VeriFYD synthetic scanner deployment verification.\n"
# Standard harmless antivirus test signature, not executable malware.
EICAR = (b'X5O!P%@AP[4' + bytes([92]) +
         b'PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*')

def fixture_archive():
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w", compression=zipfile.ZIP_STORED) as f:
        member = zipfile.ZipInfo("synthetic.test", (2026, 1, 1, 0, 0, 0))
        member.compress_type = zipfile.ZIP_STORED
        f.writestr(member, EICAR)
    return result.getvalue()

FIXTURES = dict((hashlib.sha256(value).hexdigest(), value)
                for value in (BENIGN, EICAR, fixture_archive()))
MAX_FIXTURE_SIZE = max(map(len, FIXTURES.values()))

def synthetic_scan(path: Path):
    if path.stat().st_size > MAX_FIXTURE_SIZE:
        return "inconclusive"
    payload = path.read_bytes()
    expected = FIXTURES.get(hashlib.sha256(payload).hexdigest())
    if expected is None or not secrets.compare_digest(expected, payload):
        return "inconclusive"
    return scan_file(path)

app = create_app(scanner=synthetic_scan)
