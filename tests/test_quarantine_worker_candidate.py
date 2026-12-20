import unittest
import test_quarantine_mailbox as fixtures
from upload_scanner.quarantine_mailbox import object_key, Rejected, TTL
from upload_scanner.quarantine_worker_candidate import ValidationPoller, PAGE_LIMIT

class PollerTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.ProtocolTests("test_pending_then_exact_result")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.calls=[]
        self.pages={}
        self.poller=ValidationPoller(self.fixture.mail, self.list_page,
            lambda k:self.fixture.store.path(k).exists(),self.scan,scanner_limit=1024)

    def list_page(self,cursor,limit):
        self.assertEqual(limit,PAGE_LIMIT)
        return self.pages[cursor]

    def scan(self,path):
        self.calls.append(path.read_bytes())
        return "no_detection"

    def test_page_progress_invalid_address_and_completed_results(self):
        a,b=self.fixture.submit(),self.fixture.submit()
        self.pages={None:([object_key(a.job_id,"request"),"bad/../request"],"next"),
                    "next":([object_key(b.job_id,"request")],None)}
        self.assertEqual(self.poller.tick(),{"considered":1,"scanned":1,"skipped":1,"failed":0})
        self.assertEqual(self.poller.tick()["scanned"],1)
        self.assertEqual(self.poller.tick()["scanned"],0)
        self.assertEqual(len(self.calls),2)
        self.assertEqual(self.fixture.mail.verdict(a),"no_detection")
        self.assertEqual(self.fixture.mail.verdict(b),"no_detection")

    def test_expired_and_bad_request_never_reach_engine(self):
        a=self.fixture.submit()
        self.fixture.now+=TTL
        b=self.fixture.submit()
        self.fixture.store.path(object_key(b.job_id,"request")).write_bytes(b"untrusted")
        self.pages={None:([object_key(a.job_id,"request"),object_key(b.job_id,"request")],None)}
        self.assertEqual(self.poller.tick()["failed"],2)
        self.assertFalse(self.calls)
        self.assertFalse(self.fixture.store.path(object_key(a.job_id,"result")).exists())
        self.assertFalse(self.fixture.store.path(object_key(b.job_id,"result")).exists())

    def test_bounded_page(self):
        self.pages={None:(["bad"]*(PAGE_LIMIT+1),None)}
        with self.assertRaises(Rejected):self.poller.tick()
