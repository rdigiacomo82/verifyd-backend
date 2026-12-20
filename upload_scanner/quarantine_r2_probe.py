"""Opt-in hosted synthetic validation for scoped R2 transport.

Requires TWO dedicated object credentials for the existing validation bucket,
provided through the staging runtime's secret manager. Never use production
storage credentials; no customer content, public URLs or production release.
"""
import io
import os
from pathlib import Path
import secrets
import tempfile

from upload_scanner.quarantine_mailbox import Mailbox, R2ValidationStore, BUCKET, object_key, Rejected
from upload_scanner.large_fixture_probe import make_wave, inspect, MIB
from upload_scanner.staging_runtime import EICAR, BENIGN
from upload_scanner.service import scan_file

OTHER_BUCKETS = ("verifyd-docs-private","verifyd-trust-voice-private","verifyd-videos")

def validate_scope(store):
    from botocore.exceptions import ClientError
    prefix="scope-probe/"+secrets.token_hex(16)+"/"
    store.client.list_objects_v2(Bucket=BUCKET,Prefix=prefix,MaxKeys=1)
    for bucket in OTHER_BUCKETS:
        try:
            # A newly generated prefix cannot match existing application data.
            # Do not retrieve/list any existing object or disclose response.
            store.client.list_objects_v2(Bucket=bucket,Prefix=prefix,MaxKeys=1)
        except ClientError as exc:
            if exc.response.get("ResponseMetadata",{}).get("HTTPStatusCode")!=403:
                raise Rejected("unexpected scope test response") from None
        else:
            raise Rejected("credential is not limited to validation bucket")

def run():
    if os.getenv("VERIFYD_RUN_R2_SYNTHETIC_PROBE")!="1":
        raise RuntimeError("explicit staging probe opt-in required")
    if os.getenv("RENDER_SERVICE_NAME")!="verifyd-upload-scanner-staging":
        raise RuntimeError("isolated staging scanner required")
    account=os.environ["VERIFYD_VALIDATION_R2_ACCOUNT_ID"]
    producer_access=os.environ["VERIFYD_VALIDATION_PRODUCER_ACCESS_KEY"]
    producer_secret=os.environ["VERIFYD_VALIDATION_PRODUCER_SECRET_KEY"]
    scanner_access=os.environ["VERIFYD_VALIDATION_SCANNER_ACCESS_KEY"]
    scanner_secret=os.environ["VERIFYD_VALIDATION_SCANNER_SECRET_KEY"]
    if producer_access==scanner_access or producer_secret==scanner_secret:
        raise RuntimeError("separate scoped credentials required")
    producer_store=R2ValidationStore(account,producer_access,producer_secret)
    scanner_store=R2ValidationStore(account,scanner_access,scanner_secret)
    validate_scope(producer_store); validate_scope(scanner_store)
    print("VERIFYD_R2_PROBE_SCOPE_PASS both separate credentials denied other buckets",flush=True)
    request_key,result_key=secrets.token_bytes(32),secrets.token_bytes(32)
    producer=Mailbox(producer_store,request_key,result_key)
    scanner=Mailbox(scanner_store,request_key,result_key)
    jobs=[]
    cleanup_ok=True
    try:
        with tempfile.TemporaryDirectory(prefix="verifyd-r2-synthetic-") as d:
            path=Path(d)/"sample"
            for name,data,expected in (("benign",BENIGN,"no_detection"),("test-signature",EICAR,"blocked"),
                                        ("33MiB-WAV",None,"no_detection")):
                if data is None:
                    make_wave(path,33*MIB)
                else:
                    path.write_bytes(data)
                path.chmod(0o600)
                job=producer.submit(path,authorized_limit=path.stat().st_size)
                jobs.append(job.job_id)
                status=scanner.scan_one(job.job_id,inspect if data is None else scan_file,
                                        scanner_limit=512*MIB if data is None else 32*MIB)
                if status!=expected or producer.verdict(job)!=expected:
                    raise Rejected("unexpected synthetic verdict")
                if expected=="no_detection":
                    with producer.verified_snapshot(job) as stream:
                        stream.seek(0,2)
                        if stream.tell()!=job.size:
                            raise Rejected("unexpected snapshot length")
                else:
                    try:
                        with producer.verified_snapshot(job): pass
                    except Rejected:
                        pass
                    else:
                        raise Rejected("blocked fixture was released")
                # R2 conditional write must reject duplicate publication.
                from botocore.exceptions import ClientError
                try:
                    producer_store.create_once(object_key(job.job_id,"result"),io.BytesIO(b"x"),1)
                except ClientError as exc:
                    if exc.response.get("ResponseMetadata",{}).get("HTTPStatusCode")!=412:
                        raise Rejected("unexpected conditional-write response") from None
                else:
                    raise Rejected("conditional write did not protect existing result")
                path.unlink()
                print(f"VERIFYD_R2_PROBE_FIXTURE {name} {status} conditional-write-pass",flush=True)
    finally:
        # Only the exact random keys created by this invocation. The bucket's
        # 24-hour lifecycle is a fallback for failures and partial submissions.
        for job_id in jobs:
            for kind in ("payload","request","result"):
                try:
                    producer_store.client.delete_object(Bucket=BUCKET,Key=object_key(job_id,kind))
                except Exception:
                    cleanup_ok=False
        print('VERIFYD_R2_PROBE_CLEANUP '+('PASS' if cleanup_ok else 'LIFECYCLE_FALLBACK'),flush=True)
    if not cleanup_ok:
        raise Rejected('cleanup not verified')
    print("VERIFYD_R2_PROBE_PASS scoped R2 transport and real staging scan; no public gateway",flush=True)

if __name__=="__main__":
    try:
        run()
    except Exception as exc:
        print("VERIFYD_R2_PROBE_FAIL "+type(exc).__name__,flush=True)
        raise SystemExit(1) from None
