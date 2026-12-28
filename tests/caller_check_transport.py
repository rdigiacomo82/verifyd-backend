"""Loopback-only real Redis, PostgreSQL and two ASGI processes. Synthetic credentials."""

import asyncio, json, os, subprocess, sys
from tests import voice_authenticated_load as lab
from websockets.asyncio.client import connect
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes
import hashlib, cbor2
from webauthn.helpers import bytes_to_base64url as enc
from database import get_db
from trust_voice_access import _schema, _user


def seed_key(i):
    key = ec.generate_private_key(ec.SECP256R1())
    n = key.public_key().public_numbers()
    public = cbor2.dumps(
        {1: 2, 3: -7, -1: 1, -2: n.x.to_bytes(32, "big"), -3: n.y.to_bytes(32, "big")}
    )
    owner = {"id": "load-id-" + str(i), "email_lower": f"loaduser{i}@example.test"}
    raw = os.urandom(32)
    with get_db() as conn:
        conn.cursor().execute(
            """INSERT INTO verifyd_access_keys
          (credential_id,identity_id,user_handle,public_key,sign_count) VALUES (%s,%s,%s,%s,0)""",
            (enc(raw), owner["id"], _user(owner), public),
        )

    def sign(options, origin="https://vfvid.com", flags=5):
        client = json.dumps(
            dict(
                type="webauthn.get",
                challenge=options["challenge"],
                origin=origin,
                crossOrigin=False,
            )
        ).encode()
        ad = hashlib.sha256(b"vfvid.com").digest() + bytes([flags]) + bytes(4)
        sig = key.sign(ad + hashlib.sha256(client).digest(), ec.ECDSA(hashes.SHA256()))
        return dict(
            id=enc(raw),
            rawId=enc(raw),
            type="public-key",
            response=dict(
                clientDataJSON=enc(client),
                authenticatorData=enc(ad),
                signature=enc(sig),
                userHandle=enc(bytes.fromhex(_user(owner))),
            ),
        )

    return sign


async def main():
    lab.N = 24
    tokens = lab.seed()
    _schema()
    ports = [18761, 18762]
    procs = []
    try:
        for port in ports:
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "uvicorn",
                        "tests.voice_authenticated_load:app",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        "--log-level",
                        "warning",
                        "--no-access-log",
                    ]
                )
            )
            async with lab.httpx.AsyncClient(trust_env=False) as client:
                for _ in range(100):
                    try:
                        if (
                            (
                                await client.get(
                                    f"http://127.0.0.1:{port}/trust-voice/signaling/health"
                                )
                            )
                            .json()
                            .get("shared_state_available")
                        ):
                            break
                    except Exception:
                        pass
                    await asyncio.sleep(0.15)
                else:
                    raise RuntimeError("node unavailable")
        for j, mode in enumerate(
            [
                "ok",
                "ok",
                "origin",
                "uv",
                "decline",
                "cancel",
                "revoke",
                "race",
                "absent",
                "legacy",
                "timeout",
                "wrongkey",
            ]
        ):
            i = j * 2
            scope = ["circle", "therapy"][j % 2]
            sign = seed_key(i) if mode != "absent" else None

            def ws(k):
                return connect(
                    f"ws://127.0.0.1:{ports[k%2]}/trust-voice/ws?app_scope={scope}",
                    subprotocols=["verifyd-auth-v1", "verifyd-session." + tokens[k]],
                )

            async with ws(i) as a, ws(i + 1) as b:
                receive = lab.receive
                await receive(a, "session_ready")
                await receive(b, "session_ready")
                await a.send(
                    json.dumps(
                        dict(
                            type="call_invite",
                            target_handle=f"loaduser{i+1}",
                            call_type=["audio", "video"][j % 2],
                            caller_check_v1=mode != "legacy",
                        )
                    )
                )
                cid = (await receive(a, "call_ringing"))["call_id"]
                await receive(b, "incoming_call")
                await b.send(json.dumps(dict(type="call_answer", call_id=cid)))
                for s in [a, b]:
                    assert bool(
                        (await receive(s, "call_answered")).get("caller_check_v1")
                    ) == (mode != "legacy")

                async def act(s, action, **kw):
                    await s.send(
                        json.dumps(
                            dict(type="caller_check", call_id=cid, action=action, **kw)
                        )
                    )

                async def check(s, value):
                    r = await receive(s, "caller_check", 5)
                    assert r["status"] == value, (mode, r["status"], value)
                    return r

                await act(a, "request")
                await check(a, "unavailable")
                await act(b, "request")
                if mode in ("legacy", "absent"):
                    await check(b, "unavailable")
                else:
                    pending = await check(b, "pending")
                    assert "options" not in pending
                    req = await check(a, "prompt")
                    rid = req["id"]
                    assert (
                        req["peer"] == f"loaduser{i+1}"
                        and pending["peer"] == f"loaduser{i}"
                    )
                    if mode == "decline":
                        await act(a, "decline", id=rid)
                        expected = "declined"
                    elif mode == "cancel":
                        await act(b, "cancel", id=rid)
                        expected = "cancelled"
                    else:
                        if mode == "revoke":
                            with get_db() as conn:
                                conn.cursor().execute(
                                    "UPDATE verifyd_access_keys SET revoked_at=now() WHERE identity_id=%s",
                                    (f"load-id-{i}",),
                                )
                        if mode == "timeout":
                            from redis.asyncio import Redis

                            redis = Redis.from_url(os.environ["REDIS_URL"])
                            k = "verifyd:trust-voice:call:" + cid
                            c = json.loads(await redis.get(k))
                            c["caller_check"]["until"] = 1
                            await redis.set(k, json.dumps(c), keepttl=True)
                            await redis.aclose()
                        if mode == "wrongkey":
                            sign = seed_key(i + 1)
                        proof = sign(
                            req["options"],
                            (
                                "https://example.org"
                                if mode == "origin"
                                else "https://vfvid.com"
                            ),
                            1 if mode == "uv" else 5,
                        )
                        await act(b, "approve", id=rid, proof=proof)
                        await check(b, "unavailable")
                        await act(a, "approve", id=rid, proof=proof)
                        if mode == "race":
                            await act(a, "approve", id=rid, proof=proof)
                        expected = "confirmed" if mode in ("ok", "race") else "failed"
                    if mode == "timeout":
                        await check(a, "unavailable")
                    else:
                        await check(b, expected)
                        await check(a, expected)
                        if mode == "race":
                            await check(a, "unavailable")
                        await act(a, "approve", id=rid)
                        await check(a, "unavailable")
                await a.send(json.dumps(dict(type="call_end", call_id=cid)))
                await receive(a, "call_ended")
                await receive(b, "call_ended")
                print(scope, mode, "PASS", flush=True)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait()


if __name__ == "__main__":
    asyncio.run(main())
