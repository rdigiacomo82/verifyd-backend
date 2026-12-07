"""Isolated authenticated signaling recovery test; no real users or providers."""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlparse

import httpx
from redis.asyncio import Redis
from redis.exceptions import RedisError
from websockets.asyncio.client import connect
from tests import voice_authenticated_load as fixture
from database import get_db

assert os.environ.get("VOICE_LOAD_TEST_ISOLATED") == "1"
assert urlparse(os.environ["REDIS_URL"]).hostname == "127.0.0.1"
assert urlparse(os.environ["REDIS_URL"]).port == 16379
assert urlparse(os.environ["REDIS_URL"]).path == "/15"
assert urlparse(os.environ["DATABASE_URL"]).path == "/voice_load_ci"

async def eventually(check, timeout=30):
    deadline = time.monotonic()+timeout
    while time.monotonic()<deadline:
        try:
            if await check():
                return
        except (httpx.HTTPError,RedisError,OSError,ValueError):
            pass
        await asyncio.sleep(.3)
    raise AssertionError("condition not reached")

async def main():
    fixture.N=4
    tokens=fixture.seed()
    ports=[18761,18762]
    workers=[]
    sockets={}
    redis_proc=None
    admin=Redis.from_url(os.environ["REDIS_URL"],socket_timeout=1,socket_connect_timeout=1)
    with tempfile.TemporaryDirectory(prefix="voice-router-recovery-") as directory:
        async def start_redis():
            nonlocal redis_proc
            redis_proc=subprocess.Popen(["redis-server","--bind","127.0.0.1","--port","16379","--dir",directory,"--appendonly","yes","--appendfsync","always","--save",""],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            await eventually(admin.ping)
            assert redis_proc.poll() is None
        def stop_redis():
            nonlocal redis_proc
            if redis_proc and redis_proc.poll() is None:
                redis_proc.terminate()
                redis_proc.wait(timeout=10)
            redis_proc=None
        async def attach(i, node):
            ws=await connect(f"ws://127.0.0.1:{ports[node]}/trust-voice/ws",subprotocols=["verifyd-auth-v1","verifyd-session."+tokens[i]],open_timeout=10,ping_interval=None,close_timeout=2)
            sockets[i]=ws
            ready=await fixture.receive(ws,"session_ready",10)
            assert ready["identity"]["identity_id"]=="load-id-"+str(i)
        async def pair(i,j,kind):
            a,b=sockets[i],sockets[j]
            await a.send(json.dumps({"type":"call_invite","target_handle":"loaduser"+str(j),"call_type":kind}))
            ringing,incoming=await asyncio.gather(fixture.receive(a,"call_ringing"),fixture.receive(b,"incoming_call"))
            cid=incoming["call_id"]
            assert ringing["call_id"]==cid
            await b.send(json.dumps({"type":"call_answer","call_id":cid}))
            await asyncio.gather(fixture.receive(a,"call_answered"),fixture.receive(b,"call_answered"))
            await a.send(json.dumps({"type":"call_end","call_id":cid}))
            await asyncio.gather(fixture.receive(a,"call_ended"),fixture.receive(b,"call_ended"))
            return cid
        try:
            await start_redis()
            async with httpx.AsyncClient(timeout=5) as http:
                async def health(node,available):
                    data=(await http.get(f"http://127.0.0.1:{ports[node]}/trust-voice/signaling/health")).json()
                    return data["shared_state_enabled"] is True and data["shared_state_available"] is available and data["status"]==("ok" if available else "degraded")
                for i,port in enumerate(ports):
                    workers.append(subprocess.Popen([sys.executable,"-m","uvicorn","tests.voice_authenticated_load:app","--host","127.0.0.1","--port",str(port),"--log-level","warning","--no-access-log"]))
                    await eventually(lambda i=i:health(i,True))
                await attach(0,0)
                await attach(1,1)
                before=await pair(0,1,"audio")
                stop_redis()
                await asyncio.gather(*(eventually(lambda i=i:health(i,False)) for i in range(2)))
                # Simulate device disconnect/reconnect; no live media is attempted.
                await asyncio.gather(*(ws.close() for ws in sockets.values()),return_exceptions=True)
                sockets.clear()
                await start_redis()
                await asyncio.gather(*(eventually(lambda i=i:health(i,True)) for i in range(2)))
                async def subscribed():
                    return (await admin.pubsub_numsub("verifyd:trust-voice:events:v1"))[0][1]>=2
                await eventually(subscribed)
                # Same signed tokens, opposite backend nodes, no new OTP/session.
                await attach(0,1)
                await attach(1,0)
                await attach(2,0)
                await attach(3,1)
                for ws in sockets.values():
                    await ws.send('{"type":"ping"}')
                    await fixture.receive(ws,"pong")
                after=await pair(2,3,"video")
                with get_db() as conn:
                    cur=conn.cursor()
                    cur.execute("SELECT count(*) AS n FROM verifyd_voice_calls WHERE call_id=ANY(%s) AND status='ended'",([before,after],))
                    assert cur.fetchone()["n"]==2
                    cur.execute("SELECT count(*) AS n FROM verifyd_voice_sessions WHERE revoked_at IS NULL")
                    assert cur.fetchone()["n"]==4
                print(json.dumps({"authenticated_router_outage_recovery":"passed","asgi_processes":2,"both_health_degraded_during_outage":True,"same_session_tokens_reconnected":4,"cross_node_calls_completed_before_after":2,"durable_history_rows":2,"media_tested":False,"message_replay_tested":False}),flush=True)
        finally:
            await asyncio.gather(*(ws.close() for ws in sockets.values()),return_exceptions=True)
            for proc in workers: proc.terminate()
            for proc in workers:
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill();proc.wait()
            await admin.aclose()
            stop_redis()

if __name__=="__main__":
    asyncio.run(asyncio.wait_for(main(),timeout=150))
