"""Optional fast ingress and safe MIME capture security regressions."""
import os
import ssl
import unittest
from email.message import EmailMessage
from unittest.mock import MagicMock, patch

import trust_voice_circle_email_apex_gateway as gateway
import trust_voice_circle_email_idle as idle
from trust_voice_circle_email_transport import extract_hostinger_mime_files


def sample_attachment(filename="note.txt", content=b"Safe plain text"):
    mail = EmailMessage()
    mail["From"] = "sender@gmail.com"
    mail["To"] = "roberttest22@vfvid.com"
    mail["Subject"] = "New attachment"
    mail["Received"] = ("from google.example by fr-int-smtpin22.hostinger.io "
                        "(mx.hostinger.com) with ESMTPS "
                        "for <roberttest22@vfvid.com>;")
    mail.set_content("Test")
    mail.add_attachment(content, maintype="text", subtype="plain",
                        filename=filename)
    return mail


class HostingerAttachmentTests(unittest.TestCase):
    TRUSTED = frozenset({"fr-int-smtpin22.hostinger.io"})

    def test_attachment_flag_off_never_adds_mime_object(self):
        with patch.dict(os.environ,
                        {"VERIFYD_CIRCLE_EMAIL_APEX_ATTACHMENT_CAPTURE_ENABLED": "false"}):
            owner, received = gateway.parse_catchall(
                sample_attachment().as_bytes(), self.TRUSTED)
        self.assertEqual(owner, "roberttest22")
        self.assertNotIn("_hostinger_verified_mime", received)
        self.assertTrue(received["attachments"])

    def test_opt_in_uses_exact_verified_envelope(self):
        with patch.dict(os.environ,
                        {"VERIFYD_CIRCLE_EMAIL_APEX_ATTACHMENT_CAPTURE_ENABLED": "true"}):
            owner, received = gateway.parse_catchall(
                sample_attachment().as_bytes(), self.TRUSTED)
        self.assertEqual(owner, "roberttest22")
        mime = received["_hostinger_verified_mime"]
        files, omitted = extract_hostinger_mime_files(mime)
        self.assertEqual(omitted, 0)
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0]["filename"], "note.txt")
        self.assertEqual(files[0]["bytes"], b"Safe plain text")
        self.assertEqual(files[0]["content_type"], "text/plain")

    def test_spoofed_hostinger_header_cannot_enable_capture(self):
        raw = sample_attachment()
        raw.replace_header(
            "Received", "from x by untrusted.example "
                        "for <roberttest22@vfvid.com>;")
        with patch.dict(os.environ,
                        {"VERIFYD_CIRCLE_EMAIL_APEX_ATTACHMENT_CAPTURE_ENABLED": "true"}):
            self.assertEqual(gateway.parse_catchall(
                raw.as_bytes(), self.TRUSTED), (None, None))

    def test_executable_and_large_files_are_withheld(self):
        mail = sample_attachment(filename="malware.exe", content=b"unsafe")
        files, omitted = extract_hostinger_mime_files(mail)
        self.assertEqual(files, [])
        self.assertEqual(omitted, 1)
        oversized = sample_attachment(
            filename="large.txt", content=b"A" * (8 * 1024 * 1024 + 1))
        files, omitted = extract_hostinger_mime_files(oversized)
        self.assertEqual(files, [])
        self.assertEqual(omitted, 1)

    def test_more_than_three_files_are_not_exposed(self):
        mail = sample_attachment()
        for i in range(4):
            mail.add_attachment(b"X", maintype="text", subtype="plain",
                                filename=f"extra{i}.txt")
        files, omitted = extract_hostinger_mime_files(mail)
        self.assertEqual(len(files), 3)
        self.assertEqual(omitted, 2)


class ListenerTests(unittest.TestCase):
    def test_disabled_refuses_to_run_without_imap(self):
        with patch.dict(os.environ, {"VERIFYD_CIRCLE_EMAIL_IDLE_ENABLED": "false"}):
            with patch.object(idle.imaplib, "IMAP4_SSL") as factory:
                self.assertEqual(idle.main(), 2)
                factory.assert_not_called()

    def test_gateway_disabled_refuses_to_run(self):
        with patch.dict(os.environ, {"VERIFYD_CIRCLE_EMAIL_IDLE_ENABLED": "true"}):
            with patch.object(idle, "configured", return_value=False):
                self.assertEqual(idle.main(), 2)

    def test_wrong_mailbox_fails_closed(self):
        with patch.dict(os.environ, {
            "VERIFYD_CIRCLE_EMAIL_IDLE_ENABLED": "true",
            "VERIFYD_CIRCLE_EMAIL_IDLE_EXPECTED_USER": "circleinbound@vfvid.com",
            "VERIFYD_CIRCLE_EMAIL_HOSTINGER_IMAP_USER": "support@vfvid.com",
        }):
            with patch.object(idle, "configured", return_value=True):
                with patch.object(idle.imaplib, "IMAP4_SSL") as connect:
                    self.assertEqual(idle.main(), 2)
                    connect.assert_not_called()

    def test_idle_uses_read_only_mailbox(self):
        class Idler:
            def __enter__(self):
                return iter([("EXISTS", [b"4"])])
            def __exit__(self, *_):
                return False

        class FakeConn:
            capabilities = (b"IDLE",)
            def __init__(self):
                self.selected = []
                self.logged_out = False
            def login(self, *_):
                return "OK", []
            def select(self, name, readonly=False):
                self.selected.append((name, readonly))
                return "OK", []
            def idle(self, duration=None):
                return Idler()
            def logout(self):
                self.logged_out = True

        fake = FakeConn()
        count = []
        def done():
            count.append(True)
            if len(count) == 2:
                idle._STOP.set()
        idle._STOP.clear()
        try:
            with patch.object(idle.imaplib, "IMAP4_SSL", return_value=fake):
                with patch.object(idle, "_ingest", side_effect=done):
                    with patch.dict(os.environ, {
                        "VERIFYD_CIRCLE_EMAIL_HOSTINGER_IMAP_USER": "circleinbound@vfvid.com",
                        "VERIFYD_CIRCLE_EMAIL_HOSTINGER_IMAP_PASSWORD": "test-only"
                    }):
                        idle._watch_connection()
            self.assertEqual(count, [True, True])
            self.assertEqual(fake.selected, [("INBOX", True)])
            self.assertTrue(fake.logged_out)
        finally:
            idle._STOP.clear()


class CronWindowTests(unittest.TestCase):
    def test_utc_deadline_reserves_time_before_next_cron(self):
        self.assertEqual(idle._next_cron_cutoff_utc(3000.0), 3235.0)
        self.assertEqual(idle._next_cron_cutoff_utc(3275.0), 3260.0)
        self.assertEqual(idle._next_cron_cutoff_utc(3110.0), 3260.0)

    def test_opt_in_off_does_not_connect(self):
        with patch.dict(os.environ, {
            "VERIFYD_CIRCLE_EMAIL_APEX_FAST_WINDOW_ENABLED": "false",
        }):
            with patch.object(idle.imaplib, "IMAP4_SSL") as connect:
                idle.watch_current_cron_window()
                connect.assert_not_called()

    def test_wrong_mailbox_refuses_to_connect(self):
        with patch.dict(os.environ, {
            "VERIFYD_CIRCLE_EMAIL_APEX_FAST_WINDOW_ENABLED": "true",
            "VERIFYD_CIRCLE_EMAIL_IDLE_EXPECTED_USER": "circleinbound@vfvid.com",
            "VERIFYD_CIRCLE_EMAIL_HOSTINGER_IMAP_USER": "support@vfvid.com",
        }):
            with patch.object(idle.imaplib, "IMAP4_SSL") as connect:
                idle.watch_current_cron_window()
                connect.assert_not_called()

    def test_cron_listener_reads_only_and_wakes_once(self):
        class Clock:
            t = 0.0
            def monotonic(self):
                return self.t
        clock = Clock()
        class Idler:
            def __enter__(self):
                return iter([("EXISTS", [b"18"])])
            def __exit__(self, *_):
                return False
        class FakeConn:
            capabilities = ("IDLE",)
            def __init__(self):
                self.selected = []
                self.logged_out = False
                self.durations = []
            def login(self, *_):
                return "OK", []
            def select(self, name, readonly=False):
                self.selected.append((name, readonly))
                return "OK", []
            def idle(self, duration=None):
                self.durations.append(duration)
                return Idler()
            def logout(self):
                self.logged_out = True
        fake = FakeConn()
        def on_ingest():
            clock.t += 240.0
        with patch.dict(os.environ, {
            "VERIFYD_CIRCLE_EMAIL_APEX_FAST_WINDOW_ENABLED": "true",
            "VERIFYD_CIRCLE_EMAIL_IDLE_EXPECTED_USER": "circleinbound@vfvid.com",
            "VERIFYD_CIRCLE_EMAIL_HOSTINGER_IMAP_USER": "circleinbound@vfvid.com",
            "VERIFYD_CIRCLE_EMAIL_HOSTINGER_IMAP_PASSWORD": "mock-password",
        }):
            with patch.object(idle.time, "time", return_value=3010.0):
                with patch.object(idle.time, "monotonic", side_effect=clock.monotonic):
                    with patch.object(idle.imaplib, "IMAP4_SSL", return_value=fake):
                        with patch.object(idle, "_ingest", side_effect=on_ingest) as ingest:
                            idle.watch_current_cron_window()
        self.assertEqual(fake.selected, [("INBOX", True)])
        self.assertTrue(fake.logged_out)
        self.assertEqual(ingest.call_count, 1)
        self.assertEqual(fake.durations, [30])

    def test_cron_listener_reconnects_once_and_catches_up(self):
        clock=[0.0]
        conn=MagicMock()
        conn.capabilities=(b"IDLE",)
        conn.select.return_value=("OK",[])
        def catch_up():
            clock[0]=240.0
        with patch.dict(os.environ, {
            "VERIFYD_CIRCLE_EMAIL_APEX_FAST_WINDOW_ENABLED":"true",
            "VERIFYD_CIRCLE_EMAIL_IDLE_EXPECTED_USER":"circleinbound@vfvid.com",
            "VERIFYD_CIRCLE_EMAIL_HOSTINGER_IMAP_USER":"circleinbound@vfvid.com",
            "VERIFYD_CIRCLE_EMAIL_HOSTINGER_IMAP_PASSWORD":"test-only",
        }), patch.object(idle.time,"time",return_value=3010), patch.object(idle.time,"monotonic",side_effect=lambda:clock[0]), patch.object(idle._STOP,"wait",return_value=False), patch.object(idle.imaplib,"IMAP4_SSL",side_effect=[TimeoutError(),conn]) as factory, patch.object(idle,"_ingest",side_effect=catch_up) as ingest:
            idle.watch_current_cron_window()
        self.assertEqual(factory.call_count,2)
        ingest.assert_called_once()
        conn.select.assert_called_once_with("INBOX",readonly=True)
        conn.logout.assert_called_once()

    def test_cron_listener_reconnects_after_tls_eof(self):
        clock=[0.0]
        conn=MagicMock()
        conn.capabilities=(b"IDLE",)
        conn.select.return_value=("OK",[])
        def catch_up():
            clock[0]=240.0
        with patch.dict(os.environ, {
            "VERIFYD_CIRCLE_EMAIL_APEX_FAST_WINDOW_ENABLED":"true",
            "VERIFYD_CIRCLE_EMAIL_IDLE_EXPECTED_USER":"circleinbound@vfvid.com",
            "VERIFYD_CIRCLE_EMAIL_HOSTINGER_IMAP_USER":"circleinbound@vfvid.com",
            "VERIFYD_CIRCLE_EMAIL_HOSTINGER_IMAP_PASSWORD":"test-only",
        }), patch.object(idle.time,"time",return_value=3010), patch.object(idle.time,"monotonic",side_effect=lambda:clock[0]), patch.object(idle._STOP,"wait",return_value=False), patch.object(idle.imaplib,"IMAP4_SSL",side_effect=[ssl.SSLEOFError(),conn]) as factory, patch.object(idle,"_ingest",side_effect=catch_up) as ingest:
            idle.watch_current_cron_window()
        self.assertEqual(factory.call_count,2)
        ingest.assert_called_once()
        conn.select.assert_called_once_with("INBOX",readonly=True)
        conn.logout.assert_called_once()

    def test_cron_listener_does_not_reconnect_near_cutoff(self):
        with patch.dict(os.environ, {
            "VERIFYD_CIRCLE_EMAIL_APEX_FAST_WINDOW_ENABLED":"true",
            "VERIFYD_CIRCLE_EMAIL_IDLE_EXPECTED_USER":"circleinbound@vfvid.com",
            "VERIFYD_CIRCLE_EMAIL_HOSTINGER_IMAP_USER":"circleinbound@vfvid.com",
            "VERIFYD_CIRCLE_EMAIL_HOSTINGER_IMAP_PASSWORD":"test-only",
        }), patch.object(idle.time,"time",return_value=3210), patch.object(idle.time,"monotonic",return_value=0), patch.object(idle.imaplib,"IMAP4_SSL",side_effect=TimeoutError()) as factory, patch.object(idle,"_ingest") as ingest:
            idle.watch_current_cron_window()
        factory.assert_called_once()
        ingest.assert_not_called()

    def test_cron_gateway_calls_watcher_only_after_success(self):
        import trust_voice_circle_email_apex_gateway as gateway
        with patch.dict(os.environ, {
            "VERIFYD_CIRCLE_EMAIL_APEX_FAST_WINDOW_ENABLED": "true",
        }):
            with patch.object(gateway, "ingest_batch",
                              return_value={"status": "ok", "processed": 0,
                                            "quarantined": 0, "skipped": 0}):
                with patch.object(gateway, "_probe_private_attachment_storage"):
                    with patch.object(idle, "watch_current_cron_window") as listener:
                        self.assertEqual(gateway.main(), 0)
                        listener.assert_called_once()
            with patch.object(gateway, "ingest_batch",
                              side_effect=RuntimeError("fake failure")):
                with patch.object(idle, "watch_current_cron_window") as listener:
                    self.assertEqual(gateway.main(), 1)
                    listener.assert_not_called()


if __name__ == "__main__":
    unittest.main()
