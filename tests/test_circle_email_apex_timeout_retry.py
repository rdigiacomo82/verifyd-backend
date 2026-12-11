"""Bounded initial IMAP timeout recovery; no real mail, credentials or network."""
import imaplib
import ssl
import sys
import types
import psycopg2
import unittest
from unittest.mock import MagicMock, patch
import trust_voice_circle_email_apex_gateway as gateway

OK = {"status":"ok","processed":1,"quarantined":0}

class InitialIMAPRetry(unittest.TestCase):
    def setUp(self):
        self.sleep=self.enterContext(patch.object(gateway.time,"sleep"))
        self.probe=self.enterContext(patch.object(gateway,"_probe_private_attachment_storage"))
        self.listener=self.enterContext(patch("trust_voice_circle_email_idle.watch_current_cron_window"))
        self.enterContext(patch.dict("os.environ",{"VERIFYD_CIRCLE_EMAIL_APEX_FAST_WINDOW_ENABLED":"true"}))
    def test_login_or_connect_timeout_retries_once_and_listener_starts_only_after_success(self):
        for stage in ("imap_login","imap_connect"):
            with self.subTest(stage=stage):
                self.sleep.reset_mock();self.probe.reset_mock();self.listener.reset_mock()
                attempts=[]
                def ingest():
                    attempts.append(1)
                    if len(attempts)==1:
                        gateway._stage(stage)
                        raise TimeoutError("secret-mailbox-example")
                    return OK.copy()
                with patch.object(gateway,"ingest_batch",side_effect=ingest) as run:
                    with self.assertLogs(gateway.log,level="INFO") as logs:
                        self.assertEqual(gateway.main(),0)
                    self.assertEqual(run.call_count,2)
                    self.sleep.assert_called_once_with(3)
                    self.probe.assert_called_once()
                    self.listener.assert_called_once()
                    self.assertIn("retry completed status=ok"," ".join(logs.output))
                    self.assertNotIn("secret-mailbox-example"," ".join(logs.output))
    def test_tls_eof_at_connect_recovers_with_one_retry(self):
        calls=[]
        def ingest():
            calls.append(1)
            if len(calls)==1:
                gateway._stage("imap_connect")
                raise ssl.SSLEOFError("private provider details")
            return OK.copy()
        with patch.object(gateway,"ingest_batch",side_effect=ingest) as run:
            with self.assertLogs(gateway.log,level="INFO") as logs:
                self.assertEqual(gateway.main(),0)
            self.assertEqual(run.call_count,2)
            self.sleep.assert_called_once_with(3)
            self.listener.assert_called_once()
            self.assertNotIn("private provider details"," ".join(logs.output))

    def test_persistent_tls_eof_remains_failure(self):
        def ingest():
            gateway._stage("imap_connect")
            raise ssl.SSLEOFError("private")
        with patch.object(gateway,"ingest_batch",side_effect=ingest) as run:
            self.assertEqual(gateway.main(),1)
            self.assertEqual(run.call_count,2)
            self.sleep.assert_called_once_with(3)
            self.listener.assert_not_called()

    def test_tls_retry_never_replays_uid_work_or_weakens_verification(self):
        for phase,exc in (
            ("imap_connect",ssl.SSLCertVerificationError("verify failed")),
            ("imap_connect",ssl.SSLError("wrong protocol")),
            ("uid_search",ssl.SSLEOFError("closed")),
            ("checkpoint",ssl.SSLEOFError("closed")),
            ("store_received",ssl.SSLEOFError("closed")),
        ):
            with self.subTest(phase=phase,exc=type(exc).__name__):
                def ingest():
                    gateway._stage(phase)
                    raise exc
                with patch.object(gateway,"ingest_batch",side_effect=ingest) as run:
                    self.assertEqual(gateway.main(),1)
                    run.assert_called_once()
        self.sleep.assert_not_called()
        self.listener.assert_not_called()

    def test_persistent_timeout_still_fails_and_no_listener(self):
        def ingest():
            gateway._stage("imap_login")
            raise TimeoutError("private-details")
        with patch.object(gateway,"ingest_batch",side_effect=ingest) as run:
            with self.assertLogs(gateway.log,level="WARNING") as logs:
                self.assertEqual(gateway.main(),1)
            self.assertEqual(run.call_count,2)
            self.sleep.assert_called_once_with(3)
            self.probe.assert_not_called()
            self.listener.assert_not_called()
            self.assertIn("failed stage=imap_login error=TimeoutError"," ".join(logs.output))
            self.assertNotIn("private-details"," ".join(logs.output))
    def test_no_retry_after_processing_starts_or_for_db_timeout(self):
        for phase in ("schema","advisory_lock","imap_select","uid_search","store_received","checkpoint","replay_quarantine"):
            with self.subTest(phase=phase):
                def ingest():
                    gateway._stage(phase)
                    raise TimeoutError("private")
                with patch.object(gateway,"ingest_batch",side_effect=ingest) as run:
                    self.assertEqual(gateway.main(),1)
                    run.assert_called_once()
        self.sleep.assert_not_called()
        self.listener.assert_not_called()
    def test_no_retry_for_login_rejection(self):
        def ingest():
            gateway._stage("imap_login")
            raise imaplib.IMAP4.error("authentication rejected")
        with patch.object(gateway,"ingest_batch",side_effect=ingest) as run:
            self.assertEqual(gateway.main(),1)
            run.assert_called_once()
        self.sleep.assert_not_called()
        self.listener.assert_not_called()
    def test_stale_stage_cannot_cause_retry(self):
        gateway._stage("imap_login")
        with patch.object(gateway,"ingest_batch",side_effect=TimeoutError("startup")) as run:
            self.assertEqual(gateway.main(),1)
            run.assert_called_once()
        self.sleep.assert_not_called()
    def test_healthy_or_busy_batch_never_retries(self):
        for status in ("ok","busy","disabled"):
            with self.subTest(status=status):
                with patch.object(gateway,"ingest_batch",return_value={"status":status,"processed":0,"quarantined":0}) as run:
                    self.assertEqual(gateway.main(),0)
                    run.assert_called_once()
        self.sleep.assert_not_called()
        self.listener.assert_called_once()


class StartupDatabaseRecovery(unittest.TestCase):
    def test_schema_connection_failure_recovers_once(self):
        calls=[]
        def ingest():
            calls.append(1)
            if len(calls)==1:
                gateway._stage("schema")
                raise psycopg2.OperationalError("server closed the connection unexpectedly: private-data")
            return OK.copy()
        with patch.object(gateway,"ingest_batch",side_effect=ingest) as batch, patch.object(gateway.time,"sleep") as sleep:
            with self.assertLogs(gateway.log,level="INFO") as logs:
                self.assertEqual(gateway._initial_batch_with_retry(),OK)
            self.assertEqual(batch.call_count,2)
            sleep.assert_called_once_with(3)
            self.assertNotIn("private-data"," ".join(logs.output))

    def test_persistent_db_startup_failure_still_raises(self):
        def ingest():
            gateway._stage("schema")
            raise psycopg2.OperationalError("connection refused")
        with patch.object(gateway,"ingest_batch",side_effect=ingest) as batch, patch.object(gateway.time,"sleep"):
            with self.assertRaises(psycopg2.OperationalError):
                gateway._initial_batch_with_retry()
            self.assertEqual(batch.call_count,2)

    def test_credential_tls_and_post_startup_failures_never_retry(self):
        for stage,exc in (
            ("schema",psycopg2.OperationalError("password authentication failed")),
            ("schema",psycopg2.OperationalError("certificate verify failed")),
            ("checkpoint",psycopg2.OperationalError("connection lost")),
            ("store_received",psycopg2.OperationalError("connection lost")),
            ("uid_search",ConnectionResetError()),
            ("imap_connect",ssl.SSLCertVerificationError("verify failed")),
            ("imap_login",imaplib.IMAP4.error("auth refused")),
        ):
            self.assertFalse(gateway._retryable_startup_error(exc,stage))
        self.assertTrue(gateway._retryable_startup_error(ConnectionResetError(),"imap_connect"))
        self.assertTrue(gateway._retryable_startup_error(imaplib.IMAP4.abort("disconnect"),"imap_login"))

    def test_retry_budget_exhausted(self):
        def ingest():
            gateway._stage("imap_login")
            raise TimeoutError()
        with patch.object(gateway,"ingest_batch",side_effect=ingest) as batch, patch.object(gateway.time,"monotonic",side_effect=[0,91]), patch.object(gateway.time,"sleep") as sleep:
            with self.assertRaises(TimeoutError):
                gateway._initial_batch_with_retry()
            batch.assert_called_once()
            sleep.assert_not_called()

    def test_schema_cache_set_only_after_successful_commit(self):
        db=MagicMock()
        ctx=MagicMock()
        ctx.__enter__.return_value=db
        ctx.__exit__.side_effect=[psycopg2.OperationalError("commit failed"),False]
        get_db=MagicMock(return_value=ctx)
        schema=MagicMock()
        with patch.dict(sys.modules,{"database":types.SimpleNamespace(get_db=get_db),
                                     "trust_voice_circle_email_inbound":types.SimpleNamespace(ensure_inbound_schema=schema)}), patch.object(gateway,"_SCHEMA_READY",False):
            with self.assertRaises(psycopg2.OperationalError):
                gateway._schema()
            self.assertFalse(gateway._SCHEMA_READY)
            gateway._schema()
            self.assertTrue(gateway._SCHEMA_READY)
            gateway._schema()
            self.assertEqual(get_db.call_count,2)
            self.assertEqual(schema.call_count,2)
