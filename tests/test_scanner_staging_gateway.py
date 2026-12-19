"""Synthetic-only gateway contract; no network or live credentials."""
import hashlib
import json
import ssl
import unittest
import httpx
from upload_scanner.staging_gateway import app_for
from upload_scanner.staging_runtime import BENIGN

class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.seen = []
        def upstream(request):
            self.seen.append(request)
            return httpx.Response(200, stream=httpx.ByteStream(json.dumps({"status":"no_detection", "sha256":hashlib.sha256(request.content).hexdigest(), "byte_size":len(request.content)}).encode()), headers={"Content-Type":"application/json"})
        self.key = "a"*48
        self.private_key = "b"*48
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app_for(
            configuration=lambda:("https://private.invalid/v1/scan",self.key,self.private_key,ssl.create_default_context()),
            transport=httpx.MockTransport(upstream))),base_url="https://gateway.invalid")
        self.headers={"authorization":"Bearer "+self.key,"content-type":"application/octet-stream"}
    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_denied_requests_do_not_reach_scanner(self):
        for payload, key, expected in ((BENIGN, "wrong", 401),(b"not an approved test file",self.key,503),(b"x"*10000,self.key,503)):
            result=await self.client.post("/v1/scan",content=payload,headers={**self.headers,"authorization":"Bearer "+key})
            self.assertEqual(result.status_code,expected)
        self.assertEqual(self.seen,[])

    async def test_valid_fixture_uses_only_private_token_and_url(self):
        result=await self.client.post("/v1/scan",content=BENIGN,headers={**self.headers,"x-client-user-id":"synthetic-user"})
        self.assertEqual(result.status_code,200)
        self.assertEqual(len(self.seen),1)
        sent=self.seen[0]
        self.assertEqual(str(sent.url),"https://private.invalid/v1/scan")
        self.assertEqual(sent.headers["authorization"],"Bearer "+self.private_key)
        self.assertNotIn("x-client-user-id",sent.headers)
        self.assertEqual(sent.content,BENIGN)

if __name__ == "__main__":
    unittest.main()
