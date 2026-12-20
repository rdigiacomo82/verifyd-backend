"""Exercise the actual handlers with synthetic storage and two plan identities."""
import ast
import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch
from fastapi import HTTPException
from fastapi.responses import JSONResponse, RedirectResponse
from upload_scanner.legacy_delivery_guard import FLAG, key_hash

ROOT = Path(__file__).resolve().parents[1]


def bind(filename, names, env):
    tree = ast.parse((ROOT / filename).read_text())
    tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
    assert len(tree.body) == len(names)
    for node in tree.body:
        node.decorator_list = []
    exec(compile(tree, filename, "exec"), env)


class MediaLinks(TestCase):
    def setUp(self):
        self.db = MagicMock()
        self.cur = self.db.get_db.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        self.cur.fetchone.return_value = None
        self.client = MagicMock()
        self.client.generate_presigned_url.side_effect = ["https://example.invalid/first","https://example.invalid/next"]
        env = dict(BUCKET="verifyd-videos", CERT_URL_TTL=518400, PUBLIC_URL="",
                   _get_client=lambda:self.client, private_docs_id=lambda x:x.startswith("docs-"),
                   get_certified_key=lambda x:"certified/free/"+x+".mp4",
                   get_certified_audio_key=lambda x:"certified-audio/free/"+x+".wav",
                   get_trust_desk_package_key=lambda x:"trust-desk/free/"+x+".zip",
                   trust_desk_package_exists=lambda x:True, certified_exists=lambda x:True,
                   r2_available=lambda:True)
        bind("storage.py", {"get_download_url","get_audio_download_url","get_trust_desk_download_url"}, env)
        self.storage = SimpleNamespace(**env)
        self.redis = MagicMock()
        self.routes = dict(JSONResponse=JSONResponse,RedirectResponse=RedirectResponse,
                           HTTPException=HTTPException,increment_downloads=MagicMock(),log=MagicMock(),
                           get_user_status=lambda email:{"plan":"pro" if email=="a@example.invalid" else "free"})
        bind("main.py", {"download","pro_download","download_audio","download_photo","download_trust_desk_package"},self.routes)
        for ctx in (patch.dict(os.environ,{FLAG:"1"}),patch.dict(sys.modules,{
                "storage":self.storage,"database":self.db,"redis":self.redis,
                "docs_bulk_auth":SimpleNamespace(is_docs_job=lambda x:False)})):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_denials_precede_redirect_or_fallback(self):
        for name, key in (("download","certified/free/demo.mp4"),
                          ("pro_download","certified/enterprise/demo.mp4"),
                          ("download_audio","certified-audio/creator/demo.ogg"),
                          ("download_photo","certified-photos/pro/demo.webp"),
                          ("download_trust_desk_package","trust-desk/free/demo.zip")):
            for status in (422,503):
                self.cur.fetchone.side_effect = [(1,)] if status==422 else RuntimeError()
                with self.assertRaises(HTTPException) as caught:
                    args = ("demo","a@example.invalid") if name=="pro_download" else ("demo",)
                    result = self.routes[name](*args)
                    if asyncio.iscoroutine(result):
                        asyncio.run(result)
                self.assertEqual(caught.exception.status_code,status)
                self.assertIn(key_hash(key),self.cur.execute.call_args.args[1][1])
        self.client.generate_presigned_url.assert_not_called()
        self.client.get_object.assert_not_called()
        self.redis.from_url.assert_not_called()

    def test_plan_and_private_docs_before_issuance(self):
        self.assertEqual(self.routes["pro_download"]("demo","b@example.invalid").status_code,403)
        for name in ("download","download_trust_desk_package","pro_download"):
            self.assertEqual(self.routes[name]("docs-private").status_code,404)
        self.client.generate_presigned_url.assert_not_called()
        self.cur.execute.assert_not_called()

    def test_fresh_link_on_reopen(self):
        for tag in ("first","next"):
            resp=self.routes["pro_download"]("demo","a@example.invalid")
            self.assertEqual(resp.headers["location"],"https://example.invalid/"+tag)
            self.assertEqual(self.client.generate_presigned_url.call_args.kwargs["ExpiresIn"],518400)

    def test_standalone_signers_refuse_denied_keys(self):
        self.cur.fetchone.return_value=(1,)
        for fn in (self.storage.get_download_url,self.storage.get_audio_download_url,self.storage.get_trust_desk_download_url):
            with self.assertRaises(HTTPException) as caught:
                fn("demo")
            self.assertEqual(caught.exception.status_code,422)
        self.client.generate_presigned_url.assert_not_called()
