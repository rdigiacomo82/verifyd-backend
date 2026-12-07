"""Actual Voice ASGI router, 1,200 synthetic authenticated sockets, two processes.
Only disposable CI PostgreSQL/Redis on loopback. No external push or media."""
import asyncio
import json
import os
import secrets
import subprocess
import sys
import time
from urllib.parse import urlparse

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

N=1200
assert os.environ.get("VOICE_LOAD_TEST_ISOLATED")=="1"
assert urlparse(os.environ["DATABASE_URL"]).hostname=="127.0.0.1"
assert urlparse(os.environ["DATABASE_URL"]).path=="/voice_load_ci"
assert urlparse(os.environ["REDIS_URL"]).hostname=="127.0.0.1"
assert urlparse(os.environ["REDIS_URL"]).path=="/15"
os.environ["VERIFYD_TRUST_VOICE_SESSION_SECRET"]=os.environ.get("VERIFYD_TRUST_VOICE_SESSION_SECRET") or secrets.token_hex(32)
os.environ["VERIFYD_TRUST_VOICE_SIGNALING_ENABLED"]="1"
os.environ["VERIFYD_TRUST_VOICE_SHARED_STATE_ENABLED"]="1"
os.environ["VERIFYD_TRUST_VOICE_WEBRTC_ENABLED"]="1"
os.environ["VERIFYD_TRUST_VOICE_ENABLED"]="1"

from fastapi import FastAPI
from contextlib import asynccontextmanager
from database import get_db, init_db
from trust_voice_identity import _ensure_identity_schema
from trust_voice_signaling import router, _sign, _now_iso, ensure_persistent_session_schema, ensure_call_history_schema
from trust_voice_shared_state import close_voice_shared_state

@asynccontextmanager
async def lifespan(app):
    ensure_persistent_session_schema()
    ensure_call_history_schema()
    yield
    await close_voice_shared_state()

app=FastAPI(lifespan=lifespan)
app.include_router(router)

def seed():
    init_db()
    _ensure_identity_schema()
    ensure_persistent_session_schema()
    ensure_call_history_schema()
    now=_now_iso()
    tokens=[]
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT count(*) AS n FROM verifyd_identities")
        assert cur.fetchone()["n"]==0
        for i in range(N):
            ident="load-id-"+str(i)
            handle="loaduser"+str(i)
            sid="load-session-"+str(i)
            cur.execute("""INSERT INTO verifyd_identities
                (id,email_lower,handle,handle_lower,display_name,status,email_verified,can_receive_calls,created_at,updated_at)
                VALUES (%s,%s,%s,%s,%s,'active',TRUE,TRUE,%s,%s)""",
                (ident,handle+"@example.test",handle,handle,handle,now,now))
            cur.execute("""INSERT INTO verifyd_voice_sessions(session_id,identity_id,created_at,last_seen_at)
                VALUES (%s,%s,%s,%s)""",(sid,ident,now,now))
            tokens.append(_sign({"purpose":"trust_voice_session","identity_id":ident,"session_id":sid}))
    return tokens

async def receive(ws,kind,timeout=25):
    obj=json.loads(await asyncio.wait_for(ws.recv(),timeout))
    assert obj["type"]==kind, (kind,obj.get("type"),obj.get("reason"),obj.get("error"))
    return obj

async def main():
    from redis.asyncio import Redis
    r=Redis.from_url(os.environ["REDIS_URL"])
    assert await r.dbsize()==0
    await r.aclose()
    tokens=seed()
    processes=[]
    clients={}
    ports=[18761,18762]
    try:
        # Sequential readiness avoids racing first-time schema initialization.
        async with httpx.AsyncClient(timeout=3) as http:
            for port in ports:
                proc=subprocess.Popen([sys.executable,"-m","uvicorn","tests.voice_authenticated_load:app","--host","127.0.0.1","--port",str(port),"--log-level","warning","--no-access-log","--ws-ping-interval","60"])
                processes.append(proc)
                for attempt in range(100):
                    assert proc.poll() is None
                    try:
                        resp=await http.get(f"http://127.0.0.1:{port}/trust-voice/signaling/health")
                        data=resp.json()
                        if resp.status_code==200 and data.get("shared_state_available") is True:
                            break
                    except (httpx.HTTPError,ValueError): pass
                    await asyncio.sleep(.2)
                else: raise RuntimeError("Voice node not ready")
        started=time.monotonic()
        async def attach(i):
            ws=await connect(f"ws://127.0.0.1:{ports[i%2]}/trust-voice/ws",
                subprotocols=["verifyd-auth-v1","verifyd-session."+tokens[i]],
                open_timeout=30,ping_interval=None,close_timeout=3)
            clients[i]=ws
            assert ws.subprotocol=="verifyd-auth-v1"
            ready=await receive(ws,"session_ready")
            assert ready["identity"]["identity_id"]=="load-id-"+str(i)
        for offset in range(0,N,60):
            await asyncio.gather(*(attach(i) for i in range(offset,min(N,offset+60))))
        connect_seconds=time.monotonic()-started
        async def ping(i):
            t=time.monotonic()
            await clients[i].send('{"type":"ping"}')
            await receive(clients[i],"pong")
            return (time.monotonic()-t)*1000
        pings=await asyncio.gather(*(ping(i) for i in range(N)))
        await asyncio.sleep(16)
        async def pair(i):
            a,b=clients[2*i],clients[2*i+1]
            await a.send(json.dumps({"type":"call_invite","target_handle":"loaduser"+str(2*i+1),"call_type":"audio" if i%2==0 else "video"}))
            ringing,incoming=await asyncio.gather(receive(a,"call_ringing"),receive(b,"incoming_call"))
            cid=incoming["call_id"]
            assert ringing["call_id"]==cid and incoming["expires_in_seconds"]==30
            await b.send(json.dumps({"type":"call_answer","call_id":cid}))
            await asyncio.gather(receive(a,"call_answered"),receive(b,"call_answered"))
            await a.send(json.dumps({"type":"call_end","call_id":cid}))
            await asyncio.gather(receive(a,"call_ended"),receive(b,"call_ended"))
            return cid
        calls=await asyncio.gather(*(pair(i) for i in range(30)))
        with get_db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT count(*) AS n FROM verifyd_voice_calls WHERE call_id=ANY(%s) AND status='ended'",(calls,))
            assert cur.fetchone()["n"]==len(calls)
            cur.execute("UPDATE verifyd_voice_sessions SET revoked_at=%s WHERE session_id=%s",(_now_iso(),"load-session-1199"))
        await clients[N-1].send('{"type":"ping"}')
        try:
            await asyncio.wait_for(clients[N-1].recv(),10)
            raise AssertionError("Revoked session retained socket")
        except ConnectionClosed as exc:
            assert exc.code==4401
        print(json.dumps({"authenticated_sockets":N,"asgi_processes":2,"authenticated_pings":len(pings),"cross_node_completed_calls":len(calls),"durable_call_history":len(calls),"revocation_verified":True,"connect_seconds":round(connect_seconds,2),"ping_p95_ms":round(sorted(pings)[int(N*.95)-1],2)}),flush=True)
    finally:
        await asyncio.gather(*(ws.close() for ws in clients.values()),return_exceptions=True)
        for proc in processes: proc.terminate()
        for proc in processes:
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill();proc.wait()

if __name__=="__main__":
    asyncio.run(asyncio.wait_for(main(),timeout=240))
