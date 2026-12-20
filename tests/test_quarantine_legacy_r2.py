import hashlib
import unittest
from unittest.mock import AsyncMock,Mock
from fastapi import HTTPException
from upload_scanner.legacy_r2_audit import inspect_object,batch,MAX_BYTES,FLOW
class TestAudit(unittest.TestCase):
    def setUp(self):
        self.bucket="verifyd-videos";self.key="certified/free/synthetic.mp4"
        self.raw=b"synthetic media";self.etag='"abc"'
        self.head={"ContentLength":len(self.raw),"ETag":self.etag}
        self.client=Mock();self.client.head_object.return_value=self.head
        self.body=Mock();self.body.read.return_value=self.raw
        self.client.get_object.return_value={**self.head,"Body":self.body}
        self.scan=AsyncMock(return_value=True);self.ledger=Mock();self.ledger.seen.return_value=False
        self.entry={"Key":self.key,"Size":len(self.raw),"ETag":self.etag}
        self.client.get_paginator.return_value.paginate.return_value=[{"Contents":[self.entry]}]
    def inspect(self,**overrides):
        args={"client":self.client,"bucket":self.bucket,"key":self.key,"size":len(self.raw),"etag":self.etag,"scan":self.scan}
        args.update(overrides);return inspect_object(**args)
    def test_scan_requires_exact_current_bytes_and_version(self):
        self.assertEqual(self.inspect(),("no_detection",hashlib.sha256(self.raw).hexdigest()))
        self.scan.assert_awaited_once_with(FLOW,self.raw)
        self.client.get_object.assert_called_once_with(Bucket=self.bucket,Key=self.key,IfMatch=self.etag)
        self.body.close.assert_called_once()
    def test_no_data_fetch_for_oversize_or_other_bucket(self):
        self.assertEqual(self.inspect(size=MAX_BYTES+1),("unsupported",None))
        self.assertEqual(self.inspect(bucket="verifyd-upload-quarantine-production"),("unsupported",None))
        self.client.get_object.assert_not_called()
    def test_changed_version_is_never_recordable(self):
        self.client.head_object.side_effect=[self.head,{**self.head,"ETag":'"changed"'}]
        self.assertEqual(self.inspect(),("changed",None))
    def test_default_inventory_never_fetches_object_bytes(self):
        self.assertEqual(batch(self.client,self.bucket)["within_current_scan_limit"],1)
        self.client.get_object.assert_not_called();self.scan.assert_not_called()
    def test_genuine_result_ledger_only(self):
        result=batch(self.client,self.bucket,scan=self.scan,ledger=self.ledger,limit=1,pause=Mock())
        self.assertEqual(result["no_detection"],1)
        self.ledger.save.assert_called_once_with(self.bucket,self.key,self.etag,len(self.raw),hashlib.sha256(self.raw).hexdigest(),"no_detection")
        self.scan.side_effect=HTTPException(503)
        self.ledger.reset_mock(); self.ledger.seen.return_value=False
        self.assertEqual(batch(self.client,self.bucket,scan=self.scan,ledger=self.ledger,limit=1)["unavailable"],1)
        self.ledger.save.assert_not_called()
    def test_already_recorded_version_skips_scan(self):
        self.ledger.seen.return_value=True
        self.assertEqual(batch(self.client,self.bucket,scan=self.scan,ledger=self.ledger)["already_recorded"],1)
        self.client.get_object.assert_not_called()
    def test_policy_block_bound_to_bytes(self):
        self.scan.side_effect=HTTPException(422)
        self.assertEqual(self.inspect(),("blocked_by_policy",hashlib.sha256(self.raw).hexdigest()))

    def test_explicit_prefix_cannot_read_unreviewed_path(self):
        with self.assertRaises(ValueError):
            batch(self.client,self.bucket,prefix="unreviewed/")
        self.client.get_paginator.assert_not_called()
        self.assertEqual(batch(self.client,self.bucket,prefix="uploads/")["other_prefix"],1)
        self.client.get_paginator.return_value.paginate.assert_called_once_with(
            Bucket=self.bucket,Prefix="uploads/",PaginationConfig={"PageSize":1000,"MaxItems":20000})
        self.client.get_object.assert_not_called()
