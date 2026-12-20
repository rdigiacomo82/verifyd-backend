"""Disposable scanner container only. No account credentials or external storage."""
import asyncio
import os
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException
from upload_scanner.large_fixture_probe import make_wave, MIB
from upload_scanner.service import _scan_file, scan_file_large
from upload_scanner.staging_runtime import BENIGN, EICAR
from upload_scanner.quarantine_mailbox import Mailbox
from upload_scanner import extended_path_gate as paths
from upload_scanner import quarantine_production_candidate as prod
from upload_scanner.quarantine_gate_transport import _scan_fixed_payload
import upload_scan_gate as gate
from test_quarantine_mailbox import DiskStore


async def exercise(root, engine):
    store = DiskStore(root)
    mail = Mailbox(store, os.urandom(32), os.urandom(32))
    submit = mail.submit
    def inspect(*args, **kwargs):
        job = submit(*args, **kwargs)
        mail.scan_one(job.job_id, engine, scanner_limit=paths.LARGE)
        return job
    mail.submit = inspect
    def transport(payload, **kwargs):
        return _scan_fixed_payload(payload, mailbox_factory=lambda role: mail)
    original = prod.scan_for_flow
    def bounded(flow, payload):
        return original(flow, payload, transport=transport)
    small = set(prod.ELIGIBLE_LIMITS) - {"LEGACY_R2_AUDIT"}
    assert len(small)==6 and len(paths.FLOWS)==8
    flags = {"VERIFYD_UPLOAD_SCAN_"+flow:"1" for flow in small}
    flags.update(VERIFYD_UPLOAD_SCANNER_TRANSPORT="r2_production",
                 VERIFYD_UPLOAD_SCAN_EXTENDED_PATHS="1", VERIFYD_UPLOAD_SCAN_EXTENDED_LARGE="1")
    with patch.dict(os.environ,flags,clear=True), patch.object(prod,"scan_for_flow",bounded), patch.object(prod,"_mailbox",lambda role:mail):
        for flow in sorted(small | paths.FLOWS):
            for sample in (BENIGN,EICAR):
                src=root/"synthetic"
                src.write_bytes(sample)
                src.chmod(0o600)
                try:
                    if flow in paths.FLOWS or flow=="CIRCLE_ATTACHMENT":
                        result=await gate.require_path_scan(flow,src)
                    else:
                        result=await gate.require_bytes_scan(flow,sample)
                except HTTPException as exc:
                    assert sample==EICAR and exc.status_code==422, (flow,exc.status_code)
                else:
                    assert sample==BENIGN and result is True, flow
            print("GATE_CHECK",flow,"allow and deny passed",flush=True)


def boundary(root):
    # Independent of production configuration. A skipped file must fail the probe.
    def scan(path):
        return _scan_file(path,"2147483648","3221225472",420)
    for mib in (501,2048):
        path=root/"sample.wav"
        make_wave(path,mib*MIB)
        benign=scan(path)
        path.unlink()
        archive=root/"boundary.zip"
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_STORED) as z:
            z.writestr("pad",b"")
            z.writestr("signature.test",EICAR)
        padding=mib*MIB-archive.stat().st_size
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_STORED) as z:
            with z.open("pad","w") as out:
                block=bytes(MIB)
                while padding:
                    n=min(padding,MIB)
                    out.write(block[:n])
                    padding-=n
            z.writestr("signature.test",EICAR)
        assert archive.stat().st_size==mib*MIB
        tail=scan(archive)
        archive.unlink()
        print("ENGINE_BOUNDARY",mib,"benign",benign,"archive",tail,flush=True)
        yield benign=="no_detection" and tail=="blocked"


if __name__=="__main__":
    assert os.getenv("VERIFYD_TEST_REAL_MAILBOX_ENGINE")=="1" and not os.getenv("RENDER_SERVICE_ID")
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(exercise(Path(d),scan_file_large))
        assert all(list(boundary(Path(d)))), "Engine boundary not validated"
