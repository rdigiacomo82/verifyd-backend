"""Offline regression tests: no real external service calls."""
import ast
import pathlib
import tempfile
import unittest
from unittest.mock import Mock, patch
from public_media_download import (
    PublicMediaError, resolve_public_target, matches_platform,
    download_public_media, _PinnedHTTPConnection, _PinnedHTTPSConnection,
)


def dns_answer(address):
    return [(2, 1, 6, "", (address, 443))]


class FakeResponse:
    def __init__(self, status=200, data=b"video-data", headers=None):
        self.status = status
        self.data = data
        self.headers = headers or {}
        self.closed = False

    def getheader(self, name):
        return self.headers.get(name)

    def read(self, size):
        chunk, self.data = self.data[:size], self.data[size:]
        return chunk

    def close(self):
        self.closed = True


class PublicMediaTests(unittest.TestCase):
    def target(self, url="https://cdn.example.com/movie.mp4"):
        with patch("public_media_download.socket.getaddrinfo", return_value=dns_answer("93.184.216.34")):
            return resolve_public_target(url)

    def test_exact_platform_host(self):
        self.assertTrue(matches_platform("www.youtube.com", ("youtube.com",)))
        self.assertFalse(matches_platform("youtube.com.example.com", ("youtube.com",)))
        self.assertFalse(matches_platform("example.com", ("youtube.com",)))

    def test_public_url_preserves_signed_query(self):
        target = self.target("https://cdn.example.com/path/test%20video.mp4?token=abc%2Fxyz&x=1#ignored")
        self.assertEqual(target.path, "/path/test%20video.mp4?token=abc%2Fxyz&x=1")
        self.assertEqual(target.addresses, ("93.184.216.34",))

    def test_rejects_unapproved_url_shapes(self):
        for url in ["ftp://example.com/a", "https://u:p@example.com/a", "https://example.com:22/a",
                    "https://example.com/a\n", "https://example.com\\a", "https:///missing"]:
            with self.subTest(url=url), patch("public_media_download.socket.getaddrinfo") as dns:
                with self.assertRaises(PublicMediaError):
                    resolve_public_target(url)
                dns.assert_not_called()

    def test_rejects_nonpublic_and_transition_addresses(self):
        for ip in ["127.0.0.1", "169.254.169.254", "10.0.0.1", "100.64.0.1",
                   "::1", "fc00::1", "::ffff:127.0.0.1", "224.0.0.1",
                   "64:ff9b::a00:1", "2002:0a00:1::1"]:
            with self.subTest(ip=ip), patch("public_media_download.socket.getaddrinfo", return_value=dns_answer(ip)):
                with self.assertRaises(PublicMediaError):
                    resolve_public_target("https://cdn.example.com/movie")

    def test_rejects_mixed_dns_answers(self):
        with patch("public_media_download.socket.getaddrinfo", return_value=dns_answer("93.184.216.34") + dns_answer("10.0.0.1")):
            with self.assertRaises(PublicMediaError):
                resolve_public_target("https://cdn.example.com/movie")

    def test_http_connection_pins_checked_address(self):
        t = self.target("http://cdn.example.com/movie")
        with patch("public_media_download.socket.create_connection") as connect:
            c = _PinnedHTTPConnection(t, t.addresses[0], 30)
            c.connect()
            connect.assert_called_once_with(("93.184.216.34", 80), 30)

    def test_https_preserves_hostname_verification(self):
        t = self.target()
        context = Mock()
        with patch("public_media_download.ssl.create_default_context", return_value=context), patch("public_media_download.socket.create_connection") as connect:
            c = _PinnedHTTPSConnection(t, t.addresses[0], 30)
            c.connect()
            connect.assert_called_once_with(("93.184.216.34", 443), 30)
            context.wrap_socket.assert_called_once_with(connect.return_value, server_hostname="cdn.example.com")

    def test_public_file_stream_cleanup(self):
        t = self.target()
        conn, res = Mock(), FakeResponse(data=b"valid-video")
        with tempfile.TemporaryDirectory() as tmp, patch("public_media_download._open_target", return_value=(conn, res)):
            p = pathlib.Path(tmp) / "video.mp4"
            download_public_media(t, str(p), max_bytes=100)
            self.assertEqual(p.read_bytes(), b"valid-video")
            self.assertTrue(res.closed)
            conn.close.assert_called_once()

    def test_private_redirect_not_connected(self):
        t = self.target()
        conn, res = Mock(), FakeResponse(status=302, headers={"Location":"https://private.example.com/movie"})
        with tempfile.TemporaryDirectory() as tmp, patch("public_media_download._open_target", return_value=(conn, res)) as request, patch("public_media_download.socket.getaddrinfo", return_value=dns_answer("10.0.0.1")):
            with self.assertRaises(PublicMediaError):
                download_public_media(t, str(pathlib.Path(tmp) / "video.mp4"), max_bytes=100)
            request.assert_called_once()
            conn.close.assert_called_once()

    def test_relative_redirect_revalidated(self):
        t = self.target()
        c1, c2 = Mock(), Mock()
        r1, r2 = FakeResponse(status=302, headers={"Location":"/new.mp4"}), FakeResponse(data=b"video")
        with tempfile.TemporaryDirectory() as tmp, patch("public_media_download._open_target", side_effect=[(c1,r1),(c2,r2)]) as request, patch("public_media_download.socket.getaddrinfo", return_value=dns_answer("93.184.216.35")):
            p=pathlib.Path(tmp)/"video.mp4"
            download_public_media(t, str(p), max_bytes=100)
            self.assertEqual(p.read_bytes(), b"video")
            self.assertEqual(request.call_args_list[1].args[0].path, "/new.mp4")
            self.assertEqual(request.call_args_list[1].args[0].addresses, ("93.184.216.35",))
            self.assertTrue(r1.closed and r2.closed)

    def test_https_downgrade_rejected(self):
        t = self.target()
        conn, res = Mock(), FakeResponse(status=302, headers={"Location":"http://cdn.example.com/movie"})
        with tempfile.TemporaryDirectory() as tmp, patch("public_media_download._open_target", return_value=(conn, res)) as request, patch("public_media_download.socket.getaddrinfo", return_value=dns_answer("93.184.216.34")):
            with self.assertRaises(PublicMediaError):
                download_public_media(t, str(pathlib.Path(tmp) / "video.mp4"), max_bytes=100)
            request.assert_called_once()

    def test_rejects_oversize_and_html(self):
        t = self.target()
        for res in [FakeResponse(headers={"Content-Length":"999"}),FakeResponse(data=b"x"*101),FakeResponse(headers={"Content-Type":"Text/HTML"})]:
            with self.subTest(res=res), tempfile.TemporaryDirectory() as tmp, patch("public_media_download._open_target", return_value=(Mock(),res)):
                with self.assertRaises(PublicMediaError):
                    download_public_media(t, str(pathlib.Path(tmp)/"video.mp4"), max_bytes=100)
                self.assertTrue(res.closed)

    def test_legacy_html_templates_escape_untrusted_text(self):
        source = pathlib.Path(__file__).resolve().parents[1] / "main.py"
        tree = ast.parse(source.read_text())
        functions = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ("_error_html","_payment_required_html")]
        env={"FREE_USES":3}
        exec(compile(ast.Module(body=functions,type_ignores=[]),"templates","exec"),env)
        self.assertIn("&lt;script&gt;",env["_error_html"]("<script>"))
        self.assertNotIn("<script>",env["_payment_required_html"]("<script>","<script>"))


if __name__ == "__main__":
    unittest.main()
