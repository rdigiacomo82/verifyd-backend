"""Actual ASGI two-node authenticated recovery test, disposable local services."""
import asyncio, json, os, subprocess, sys, secrets, time
from urllib.parse import urlparse
import httpx
from websockets.asyncio.client import connect
from tests import voice_authenticated_load as fixture
from database import get_db

assert os.environ.get("VOICE_LOAD_TEST_ISOLATED")=="1"
assert urlparse(os.environ["DATABASE_URL"]).hostname=="127.0.0.1"
assert urlparse(os.environ["REDIS_URL"]).hostname=="127.0.0.1"
RESUME_ENABLED = os.environ.get("VOICE_RESUME_TEST_MODE", "enabled") == "enabled"
os.environ["VERIFYD_TRUST_VOICE_CALL_RESUME_ENABLED"]="1" if RESUME_ENABLED else "0"
from trust_voice_signaling import _sign, _now_iso
PORTS=[18761,18762]

async def main():
    fixture.N=4
    tokens=fixture.seed()
    with get_db() as conn:
        conn.cursor().execute("INSERT INTO verifyd_voice_sessions(session_id,identity_id,created_at,last_seen_at) VALUES (%s,%s,%s,%s)",
            ("second-device","load-id-0",_now_iso(),_now_iso()))
    other_token=_sign({"purpose":"trust_voice_session","identity_id":"load-id-0","session_id":"second-device"})
    workers=[]; sockets=[]; cid=None
    async def attach(token,node):
        ws=await connect(f"ws://127.0.0.1:{PORTS[node]}/trust-voice/ws",subprotocols=["verifyd-auth-v1","verifyd-session."+token],ping_interval=None)
        sockets.append(ws)
        ready=await fixture.receive(ws,"session_ready")
        assert ready["call_resume"]==("session_bound_web_v1" if RESUME_ENABLED else "disabled")
        return ws
    async def send(ws,kind,**kw):
        await ws.send(json.dumps({"type":kind,**kw}))
    async def call(a,b,target,keys):
        await send(a,"call_invite",target_handle=target,call_type="video",resume_key=keys[0])
        ring,incoming=await asyncio.gather(fixture.receive(a,"call_ringing"),fixture.receive(b,"incoming_call"))
        cid=incoming["call_id"]; assert ring["call_id"]==cid
        await send(b,"call_answer",call_id=cid,resume_key=keys[1])
        answers=await asyncio.gather(fixture.receive(a,"call_answered"),fixture.receive(b,"call_answered"))
        assert all(bool(r.get("resume_enabled")) == (RESUME_ENABLED and bool(keys[0] and keys[1])) for r in answers)
        return cid
    async def heartbeat(ws,cid):
        await send(ws,"call_resume_heartbeat",call_id=cid)
        await fixture.receive(ws,"call_resume_alive")
    async def reject(ws,cid,key):
        await send(ws,"call_resume",call_id=cid,resume_key=key)
        assert (await fixture.receive(ws,"error"))["error"]=="call_resume_rejected"
    async def resume(ws,cid,key,peer):
        await send(ws,"call_resume",call_id=cid,resume_key=key)
        assert (await fixture.receive(ws,"call_resumed"))["call_id"]==cid
        await fixture.receive(peer,"call_peer_resumed")
    try:
        async with httpx.AsyncClient(timeout=3) as http:
            for port in PORTS:
                workers.append(subprocess.Popen([sys.executable,"-m","uvicorn","tests.voice_authenticated_load:app","--host","127.0.0.1","--port",str(port),"--log-level","warning","--no-access-log"]))
                for _ in range(100):
                    try:
                        if (await http.get(f"http://127.0.0.1:{port}/trust-voice/signaling/health")).json().get("shared_state_available"):break
                    except (httpx.HTTPError,ValueError):pass
                    await asyncio.sleep(.2)
                else:raise AssertionError("node not ready")
        a,b=await attach(tokens[0],0),await attach(tokens[1],1)
        keys=[secrets.token_hex(32),secrets.token_hex(32)]
        if not RESUME_ENABLED:
            cid=await call(a,b,"loaduser1",keys)
            await send(a,"call_resume",call_id=cid,resume_key=keys[0])
            assert (await fixture.receive(a,"error"))["error"]=="call_resume_disabled"
            await send(a,"webrtc_offer",call_id=cid,sdp={"type":"offer","sdp":"v=0 synthetic"})
            assert (await fixture.receive(b,"webrtc_offer"))["call_id"]==cid
            await a.close()
            assert (await fixture.receive(b,"call_ended"))["reason"]=="peer_disconnected"
            print(json.dumps({"feature_disabled_legacy_media":True,"feature_disabled_resume_rejected":True,"feature_disabled_legacy_disconnect":True}),flush=True)
            return
        from trust_voice_call_resume import binding
        assert binding("id","session","socket","a"*32) is None
        assert binding("id","session","socket",keys[0]) is not None
        cid=await call(a,b,"loaduser1",keys)
        await heartbeat(a,cid);await heartbeat(b,cid)
        stranger=await attach(tokens[2],0); await reject(stranger,cid,keys[0])
        other=await attach(other_token,1);await reject(other,cid,keys[0])
        await other.close()
        a2=await attach(tokens[0],1);await reject(a2,cid,secrets.token_hex(32))
        await resume(a2,cid,keys[0],b)
        await send(a,"call_resume_heartbeat",call_id=cid)
        assert (await fixture.receive(a,"error"))["error"]=="call_resume_rejected"
        await send(a,"webrtc_offer",call_id=cid,sdp={"type":"offer","sdp":"v=0 stale"})
        assert (await fixture.receive(a,"error"))["error"]=="call_resume_required"
        await a.close() # stale disconnect cannot clear the new binding
        await heartbeat(a2,cid)
        await a2.close()
        await asyncio.sleep(.3)
        a3=await attach(tokens[0],0)
        await resume(a3,cid,keys[0],b)
        await send(a3,"webrtc_offer",call_id=cid,sdp={"type":"offer","sdp":"v=0 synthetic"})
        assert (await fixture.receive(b,"webrtc_offer"))["call_id"]==cid
        await send(a3,"call_end",call_id=cid)
        await asyncio.gather(fixture.receive(a3,"call_ended"),fixture.receive(b,"call_ended"))
        await reject(a3,cid,keys[0])
        first=cid
        await asyncio.sleep(3.2)
        # Unmodified clients must retain immediate disconnect termination.
        legacy=await call(a3,b,"loaduser1",[None,None])
        await a3.close()
        assert (await fixture.receive(b,"call_ended"))["reason"]=="peer_disconnected"
        a3=await attach(tokens[0],0)
        await reject(a3,legacy,keys[0])
        await asyncio.sleep(3.2)
        cid=await call(a3,b,"loaduser1",keys)
        await a3.close()
        # Keep the other leg alive while the disconnected leg expires.
        for _ in range(3):
            await asyncio.sleep(4)
            await heartbeat(b,cid)
        await asyncio.sleep(4)
        await heartbeat(b,cid)
        assert (await fixture.receive(b,"call_ended",timeout=10))["reason"]=="resume_timeout"
        a4=await attach(tokens[0],0);await reject(a4,cid,keys[0])
        second=cid
        cid=await call(a4,b,"loaduser1",keys)
        with get_db() as conn:
            conn.cursor().execute("UPDATE verifyd_voice_sessions SET revoked_at=%s WHERE session_id='load-session-0'",(_now_iso(),))
        await send(b,"call_resume_heartbeat",call_id=cid)
        await fixture.receive(b,"call_ended")
        await fixture.receive(b,"error")
        with get_db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT count(*) AS n FROM verifyd_voice_calls WHERE call_id=ANY(%s) AND status='ended'",([first,second,cid],))
            assert cur.fetchone()["n"]==3
        print(json.dumps({"same_session_cross_node_resume":True,"wrong_secret_denied":True,"other_session_denied":True,"nonparticipant_denied":True,"old_socket_fenced":True,"explicit_end_terminal":True,"lease_expiry_terminal":True,"revoked_session_terminal":True,"durable_ended_rows":3,"legacy_disconnect_unchanged":True,"native_media_tested":False}),flush=True)
    finally:
        await asyncio.gather(*(ws.close() for ws in sockets),return_exceptions=True)
        for p in workers:p.terminate()
        for p in workers:
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()
if __name__=="__main__":asyncio.run(asyncio.wait_for(main(),timeout=150))
