"""Bounded validation mailbox polling; no production storage or HTTP listener.

A worker processes one page per tick, serially, using signed requests and
the existing engine callback. It never handles application authorization,
serves objects, or publishes application data. Restarting is safe because
results are created conditionally; completed objects are not rescanned.
"""
import re
from upload_scanner.quarantine_mailbox import PREFIX, Rejected, object_key

REQUEST = re.compile(re.escape(PREFIX) + r"request/([0-9a-f]{32})\Z")
PAGE_LIMIT = 16

class ValidationPoller:
    def __init__(self, mailbox, list_page, exists, scan, *, scanner_limit):
        self.mailbox, self.list_page, self.exists = mailbox,list_page,exists
        self.scan, self.scanner_limit = scan, scanner_limit
        self.cursor = None

    def tick(self):
        """Return counts only: no filenames, content, object IDs or secrets."""
        keys, next_cursor = self.list_page(self.cursor, PAGE_LIMIT)
        if not isinstance(keys,list) or len(keys) > PAGE_LIMIT:
            raise Rejected("invalid mailbox page")
        counts = {"considered":0,"scanned":0,"skipped":0,"failed":0}
        for key in keys:
            match = REQUEST.fullmatch(key) if isinstance(key,str) else None
            if not match:
                counts["skipped"]+=1
                continue
            job_id=match.group(1)
            counts["considered"]+=1
            try:
                if self.exists(object_key(job_id,"result")):
                    counts["skipped"]+=1
                    continue
                self.mailbox.scan_one(job_id,self.scan,scanner_limit=self.scanner_limit)
                counts["scanned"]+=1
            except Exception:
                # Timeouts, expired requests, invalid data, and conflicting
                # result writers never become an accepted verdict.
                counts["failed"]+=1
        # Walk pages even when elements failed; eventually restart at first
        # page. Caller must back off and alert on storage failures.
        self.cursor = next_cursor
        return counts

def r2_poller(mailbox, scan, *, scanner_limit):
    """Only the existing R2ValidationStore may be used here."""
    from upload_scanner.quarantine_mailbox import R2ValidationStore, BUCKET
    if type(mailbox.store) is not R2ValidationStore:
        raise Rejected("validation store required")
    return _fixed_r2_poller(mailbox,scan,scanner_limit=scanner_limit)

def _fixed_r2_poller(mailbox,scan,*,scanner_limit):
    from upload_scanner.quarantine_mailbox import R2ValidationStore, R2ProductionStore
    if type(mailbox.store) not in (R2ValidationStore,R2ProductionStore):
        raise Rejected("fixed mailbox storage required")
    client = mailbox.store.client
    bucket = mailbox.store.bucket
    def list_page(cursor, limit):
        args={"Bucket":bucket,"Prefix":PREFIX+"request/","MaxKeys":limit}
        if cursor is not None:
            args["ContinuationToken"]=cursor
        page=client.list_objects_v2(**args)
        if page.get("IsTruncated") and not page.get("NextContinuationToken"):
            raise Rejected("incomplete page")
        return [obj["Key"] for obj in page.get("Contents",[])],page.get("NextContinuationToken")
    def exists(key):
        from botocore.exceptions import ClientError
        try:
            client.head_object(Bucket=bucket,Key=mailbox.store._key(key))
            return True
        except ClientError as err:
            if err.response.get("Error",{}).get("Code") in ("404","NotFound","NoSuchKey"):
                return False
            raise
    return ValidationPoller(mailbox,list_page,exists,scan,scanner_limit=scanner_limit)
